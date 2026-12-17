#include <iostream>
#include "uart.hpp"
#include <opencv2/highgui.hpp>
#include <opencv2/imgproc.hpp>
#include <csignal>

static volatile std::sig_atomic_t stopped=0;
int main(int argc,char** argv) try {
    bool preview=false,enable=false,descend=false;
    int index=0;
    for(int i=1;i<argc;++i){
        std::string a=argv[i];
        if(a=="--preview") preview=true;
        else if(a=="--enable") enable=true;
        else if(a=="--descend") descend=true;
        else if(a=="--camera" && i+1<argc) index=std::stoi(argv[++i]);
        else throw std::runtime_error("align [--camera 0] [--preview | --enable [--descend]]");
    }
    require(!(preview && enable) && (!descend || enable),"invalid mode");
    auto cfg=load("config/settings.json");
    Controller ctl(cfg,descend);
    std::optional<Arm> arm;
    std::optional<Port> port;
    if(!preview){
        auto spec=load("config/arm.json");
        require(cfg.at("calibrated")==true && spec.at("verified")==true,"unverified calibration or arm");
        arm.emplace(spec);
        port.emplace(spec,enable);
    }
    std::signal(SIGINT,[](int){stopped=1;});
    std::signal(SIGTERM,[](int){stopped=1;});
    cv::VideoCapture cap(index);
    require(cap.isOpened(),"USB camera unavailable");
    cap.set(cv::CAP_PROP_FRAME_WIDTH,ctl.size.width);
    cap.set(cv::CAP_PROP_FRAME_HEIGHT,ctl.size.height);
    cap.set(cv::CAP_PROP_BUFFERSIZE,1);
    while(!stopped){
        cv::Mat image;
        require(cap.read(image),"camera lost");
        double t=now();
        if(preview){
            auto uv=ctl.detect(image);
            if(!uv.empty()) for(int i=0;i<4;i++)
                cv::line(image,uv[i],uv[(i+1)%4],{0,255,0},2);
            cv::imshow("2.1 preview",image);
            int key=cv::waitKey(1);
            if(key==27 || key=='q') break;
            continue;
        }
        auto q=port->readAngles();
        auto cmd=ctl.update(t,arm->forward(q),ctl.detect(image));
        Angles target;
        if(ctl.state=="ALIGN" || ctl.state=="DESCEND")
            target=arm->integrate(q,cmd,ctl.dt);
        else arm->reset();
        if(stopped) break;
        require(now()-t<=std::min(.05,cfg.at("max_gap_s").get<double>()),"late frame");
        port->command(target);
        if(!enable){
            std::cout<<ctl.state<<" measured="<<Json(q)<<" preview="<<Json(target)<<std::endl;
            arm->reset();
        }
        if(ctl.state=="FAULT") throw std::runtime_error("controller fault");
        if(ctl.state=="DONE" || ctl.state=="HOLD"){
            std::cout<<ctl.state<<std::endl;
            break;
        }
    }
    return 0;
} catch(const std::exception& e){
    std::cerr<<e.what()<<std::endl;
    return 1;
}
