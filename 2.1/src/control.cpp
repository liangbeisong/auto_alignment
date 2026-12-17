#include "control.hpp"
#include <opencv2/imgproc.hpp>

Pose transform(const Json& p, const Json& r) {
    require(p.size()==3 && r.size()==3,"invalid transform");
    return Pose(V(0,0,r.at(2)),V(p.at(0),p.at(1),p.at(2))) *
           Pose(V(0,r.at(1),0)) * Pose(V(r.at(0),0,0));
}
static Twist error(Pose a, Pose b) {
    const auto R=b.rotation()*a.rotation().t();
    // Preserve tiny residuals that Rodrigues may round to zero near identity.
    V w=R(0,0)+R(1,1)+R(2,2)>2.999999 ?
        .5*V(R(2,1)-R(1,2),R(0,2)-R(2,0),R(1,0)-R(0,1)) : Pose(R).rvec();
    return {b.translation()-a.translation(),w};
}
static Pose blend(Pose a, Pose b, double u) {
    auto e=error(a,b);
    return Pose(Pose(u*e.w).rotation()*a.rotation(),a.translation()+u*e.v);
}
static V limit(V x,double cap) {
    return x*std::min(1.,cap/std::max(1e-12,cv::norm(x)));
}
static Pose tool(double h) {
    return Pose(cv::Matx33d(1,0,0,0,-1,0,0,0,-1),V(0,0,h));
}

Controller::Controller(const Json& settings,bool allow):cfg(settings),descend(allow) {
    for(auto key: {"max_speed","max_omega","max_accel","max_alpha","max_gap_s",
                   "filter_s","hover_m","descent_s"})
        require(cfg.at(key).get<double>()>0,"invalid controller setting");
    const auto& h=cfg.at("hand_eye");
    camera=transform(h.at("t_ee_cam"),h.at("rpy_ee_cam"));
    offset=transform(h.at("t_tag_dock"),h.at("rpy_tag_dock"));
    const auto& c=cfg.at("camera");
    size=cv::Size(c.at("width"),c.at("height"));
    id=c.at("marker_id");
    double a=c.at("marker_size").get<double>()/2;
    points={{-a,a,0},{a,a,0},{a,-a,0},{-a,-a,0}};
    K=(cv::Mat_<double>(3,3)<<c.at("fx").get<double>(),0,c.at("cx").get<double>(),
        0,c.at("fy").get<double>(),c.at("cy").get<double>(),0,0,1);
    require(a>0 && K.at<double>(0,0)>0 && K.at<double>(1,1)>0 && id>=0 && id<50,
            "invalid camera");
    dist=cv::Mat(cfg.at("distortion").get<Angles>(),true);
    dict=cv::aruco::getPredefinedDictionary(cv::aruco::DICT_4X4_50);
    params=cv::makePtr<cv::aruco::DetectorParameters>();
    params->cornerRefinementMethod=cv::aruco::CORNER_REFINE_SUBPIX;
}

UV Controller::detect(const cv::Mat& image) const {
    require(image.size()==size,"resolution mismatch");
    std::vector<std::vector<cv::Point2f>> corners;
    std::vector<int> ids;
    cv::aruco::detectMarkers(image,dict,corners,ids,params);
    if(std::count(ids.begin(),ids.end(),id)!=1) return {};
    auto& row=corners[std::find(ids.begin(),ids.end(),id)-ids.begin()];
    return UV(row.begin(),row.end());
}

bool Controller::observe(Pose ee,const UV& uv) {
    if(uv.size()!=4) return false;
    for(auto p:uv) if(!(p.x>=0 && p.y>=0 && p.x<size.width && p.y<size.height)) return false;
    struct Candidate {double cost, alignment; Pose pose;};
    std::vector<Candidate> options;
    auto normal=tag ? tag->rotation()*V(0,0,1):V(0,0,1);
    auto solve=[&](cv::SolvePnPMethod method){
        std::vector<V> r,t;
        cv::Mat errors;
        cv::solvePnPGeneric(points,uv,K,dist,r,t,false,method,cv::noArray(),cv::noArray(),errors);
        for(size_t i=0;i<r.size();++i){
            double e=errors.at<double>(i);
            if(!std::isfinite(e) || !(cv::norm(r[i])<6.39 && t[i][2]>.01)
               || !std::isfinite(cv::norm(t[i]))) continue;
            Pose m=ee*camera*Pose(r[i],t[i]);
            options.push_back({e,normal.dot(m.rotation()*V(0,0,1)),m});
        }
    };
    solve(cv::SOLVEPNP_IPPE_SQUARE);
    if(options.empty() || options.front().cost>.5) solve(cv::SOLVEPNP_ITERATIVE);
    if(options.empty()) return false;
    std::stable_sort(options.begin(),options.end(),[](auto a,auto b){return a.cost<b.cost;});
    auto best=options.front();
    if(options.size()>1 && best.alignment<.75 && options[1].alignment>.85 &&
       options[1].cost<3*std::max(1e-6,best.cost)) best=options[1];
    double z=((ee*camera).inv()*best.pose).translation()[2];
    if(best.cost>1.5 || z<.06 || z>1.2) return false;
    if(!tag) tag=best.pose;
    else {
        auto e=error(*tag,best.pose);
        if(cv::norm(e.v)>.025 || cv::norm(e.w)>CV_PI/10) return false;
        tag=blend(*tag,best.pose,-std::expm1(-dt/cfg.at("filter_s").get<double>()));
    }
    return true;
}

Twist Controller::update(double t,Pose ee,const UV& uv) {
    if(state=="DONE" || state=="HOLD" || state=="FAULT") return {};
    auto stop=[&](const char* status){
        state=status;
        tag.reset();
        stable=good=0;
        return velocity=Twist{};
    };
    if(last<0) start=last=t;
    dt=t-last;
    last=t;
    if(!std::isfinite(t) || dt<0 || dt>cfg.at("max_gap_s").get<double>() || t-start>20)
        return stop("FAULT");
    Twist cmd;
    if(state!="DESCEND"){
        if(!observe(ee,uv)) return stop("ACQUIRE");
        good+=dt;
        if(good<.2) return {};
        state="ALIGN";
        Pose dock=*tag*offset;
        auto e=error(ee,dock*tool(cfg.at("hover_m")));
        bool close=cv::norm(e.v)<.0015 && cv::norm(e.w)<.8*CV_PI/180;
        stable=close?stable+dt:0;
        if(!close) cmd={2.5*e.v,2.5*e.w};
        if(stable>=.2){
            if(!descend) return stop("HOLD");
            state="DESCEND";
            origin=ee;
            end=dock*tool(0);
            begin=t;
        }
    } else {
        double duration=cfg.at("descent_s"), u=(t-begin)/duration;
        if(u>1.5) return stop("FAULT");
        u=std::min(1.,u);
        double s=u*u*u*(10+u*(-15+6*u)), ds=30*u*u*(1-u)*(1-u)/duration;
        auto e=error(ee,blend(origin,end,s)), ff=error(origin,end);
        if(cv::norm(e.v)>.01 || cv::norm(e.w)>.05) return stop("FAULT");
        if(u>=1 && cv::norm(e.v)<.0008 && cv::norm(e.w)<.009) return stop("DONE");
        cmd={ds*ff.v+6*e.v,ds*ff.w+6*e.w};
    }
    velocity.v+=limit(limit(cmd.v,cfg.at("max_speed"))-velocity.v,dt*cfg.at("max_accel").get<double>());
    velocity.w+=limit(limit(cmd.w,cfg.at("max_omega"))-velocity.w,dt*cfg.at("max_alpha").get<double>());
    return velocity;
}
