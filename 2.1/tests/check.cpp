#include "uart.hpp"
#include <iostream>
#include <pty.h>
#include <unistd.h>
#include <thread>

struct Sample {
    double t;
    Pose ee;
    UV uv;
    Twist expected;
    std::string state;
};

static void replay(const Json& cfg,const char* file){
    std::ifstream in(file);
    std::vector<Sample> samples;
    Sample s;
    while(in>>s.t){
        for(double& x:s.ee.matrix.val) in>>x;
        int count;
        in>>count;
        s.uv.resize(count);
        for(auto& p:s.uv) in>>p.x>>p.y;
        for(double& x:s.expected.v.val) in>>x;
        for(double& x:s.expected.w.val) in>>x;
        in>>s.state;
        samples.push_back(s);
    }
    require(!samples.empty() && samples.back().state=="DONE","incomplete trace");
    double worst=0;
    Angles times;
    for(int pass=0; pass<11; ++pass){
        Controller ctl(cfg,true);
        double t=now();
        for(auto& row:samples){
            auto v=ctl.update(row.t,row.ee,row.uv);
            require(ctl.state==row.state,"state mismatch");
            worst=std::max({worst,cv::norm(v.v-row.expected.v),cv::norm(v.w-row.expected.w)});
        }
        if(pass) times.push_back((now()-t)*1e6/samples.size());
    }
    std::sort(times.begin(),times.end());
    std::cout<<samples.size()<<" frames, worst twist difference "<<worst
             <<", C++ us/frame "<<(times[4]+times[5])/2<<std::endl;
    require(worst<1e-6,"twist mismatch");
}

static void serialTest(){
    int master,slave;
    char path[128];
    require(openpty(&master,&slave,path,nullptr,nullptr)==0,"pty");
    Json spec={{"port",path},{"baud",115200},{"joints",Angles(6)}};
    std::thread board([&]{
        ArmRequest request{};
        uint8_t buf[FRAME_BYTES];
        float q[6]={};
        for(int kind:{ARM_READ,ARM_TARGET,ARM_HOLD}){
            size_t done=0;
            while(done<sizeof buf){
                auto n=read(master,buf+done,sizeof(buf)-done);
                require(n>0,"pty short read");
                done+=n;
            }
            require(arm_rx(&request,buf,1,q)==kind,"frame mismatch");
            if(kind==ARM_READ){
                q[2]=.25f;
                arm_reply(buf,request.seq,q);
                require(write(master,buf,sizeof buf)==sizeof buf,"reply failed");
            }
            if(kind==ARM_TARGET) require(q[2]==.5f,"wrong angle");
        }
    });
    {
        Port port(spec,true);
        auto q=port.readAngles();
        require(q[2]==.25,"wrong feedback");
        q[2]=.5;
        port.command(q);
    }
    board.join();
    close(master);
    close(slave);
}

int main(int argc,char** argv){
    auto cfg=load("config/simulation.json");
    if(argc==2){replay(cfg,argv[1]);return 0;}
    Controller c(cfg,false);
    cv::Mat img(c.size,CV_8U,cv::Scalar(255)),marker;
    cv::aruco::drawMarker(cv::aruco::getPredefinedDictionary(cv::aruco::DICT_4X4_50),7,160,marker);
    marker.copyTo(img(cv::Rect(240,160,160,160)));
    auto uv=c.detect(img);
    require(uv.size()==4,"ArUco");
    for(int i=0;i<18;i++) c.update(i*.02,Pose(),uv);
    require(c.state=="ALIGN","acquisition");
    require(cv::norm(c.update(.36,Pose(),{}).v)==0 && c.state=="ACQUIRE","loss");
    c.update(.6,Pose(),uv);
    require(c.state=="FAULT","timeout");
    auto spec=load("config/arm.json");
    for(int i=0;i<6;i++)
        spec["joints"].push_back({{"a",.1},{"alpha",.8},{"d",.06},{"offset",.2},
        {"min",-2},{"max",2},{"vmax",1},{"amax",2},{"max_lag",.05}});
    Arm arm(spec);
    Angles q={.04,1.53,-1.21,1.53,-.64,-.26};
    require(cv::norm(arm.forward(q).translation()-V(.268543,.20714503,.4810564))<1e-7,"FK");
    auto goal=arm.integrate(q,{{.01,0,0},{}},.02);
    require(std::abs(goal[1]-q[1]+.02899894*.02)<1e-8,"DLS");
    for(size_t i=0;i<6;++i) require(std::abs(goal[i]-q[i])<.000801,"rate limit");
    serialTest();
}
