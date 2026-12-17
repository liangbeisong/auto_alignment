#include "control.hpp"

Arm::Arm(const Json& spec):rows(spec.at("joints")),
    tcp(transform(spec.at("tcp_xyz_m"),spec.at("tcp_rpy_rad"))) {
    require(rows.is_array() && rows.size()>=6 && rows.size()<=8,"configure 6-8 rotary joints");
    for(const auto& row:rows){
        for(auto key:{"a","alpha","d","offset","min","max","vmax","amax","max_lag"})
            require(std::isfinite(row.at(key).get<double>()),"invalid DH data");
        require(row.at("min")<row.at("max") && row.at("amax")>0 &&
                row.at("vmax")>0 && row.at("max_lag")>0,"invalid limits");
    }
    reset();
}
void Arm::reset(){
    goal.clear();
    rate.assign(rows.size(),0);
}

Pose Arm::forward(const Angles& q){
    require(q.size()==rows.size(),"wrong axis count");
    Pose T;
    std::vector<V> origins,axes;
    for(size_t i=0;i<q.size();++i){
        const auto& j=rows.at(i);
        require(std::isfinite(q[i]) && q[i]>=j.at("min") && q[i]<=j.at("max"),"joint limits");
        if(!goal.empty()) require(std::abs(goal[i]-q[i])<=j.at("max_lag"),"tracking error");
        origins.push_back(T.translation());
        axes.push_back(T.rotation()*V(0,0,1));
        T=T*Pose(V(0,0,q[i]+j.at("offset").get<double>()),V(0,0,j.at("d")))*
            Pose(V(j.at("alpha"),0,0),V(j.at("a"),0,0));
    }
    T=T*tcp;
    jac.create(6,q.size(),CV_64F);
    for(size_t i=0;i<q.size();++i){
        V v=axes[i].cross(T.translation()-origins[i]);
        for(int k=0;k<3;k++){
            jac.at<double>(k,i)=v[k];
            jac.at<double>(k+3,i)=axes[i][k];
        }
    }
    return T;
}

Angles Arm::integrate(const Angles& q,Twist cmd,double dt){
    cv::Mat sv;
    cv::SVD::compute(jac,sv);
    double sigma=sv.at<double>(5);
    require(sigma>=.005,"near singularity");
    double damping=.02+.06*std::max(0.,1.-sigma*sigma/.0016);
    cv::Mat y=(cv::Mat_<double>(6,1)<<cmd.v[0],cmd.v[1],cmd.v[2],cmd.w[0],cmd.w[1],cmd.w[2]);
    cv::Mat dq=jac.t()*(jac*jac.t()+damping*damping*cv::Mat::eye(6,6,CV_64F)).inv()*y;
    double scale=1;
    if(goal.empty()) goal=q;
    for(size_t i=0;i<q.size();++i){
        double& v=dq.at<double>(i);
        const auto& j=rows.at(i);
        if((q[i]<=j.at("min").get<double>()+1e-4 && v<0) ||
           (q[i]>=j.at("max").get<double>()-1e-4 && v>0)) v=0;
        scale=std::max(scale,std::abs(v)/j.at("vmax").get<double>());
    }
    for(size_t i=0;i<q.size();++i){
        const auto& j=rows.at(i);
        double delta=dt*j.at("amax").get<double>();
        rate[i]+=std::clamp(dq.at<double>(i)/scale-rate[i],-delta,delta);
        goal[i]+=dt*rate[i];
        require(std::isfinite(goal[i]) && goal[i]>=j.at("min") && goal[i]<=j.at("max")
            && std::abs(goal[i]-q[i])<=j.at("max_lag"),"unsafe joint command");
    }
    return goal;
}
