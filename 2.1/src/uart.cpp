#include "uart.hpp"
#include <termios.h>
#include <unistd.h>
#include <poll.h>
#include <fcntl.h>
#include <random>

Port::Port(const Json& spec,bool enable):n(spec.at("joints").size()),enabled(enable){
    require(spec.at("baud")==115200 && n>=6 && n<=8,"expected 115200 baud and 6-8 joints");
    seq=std::random_device{}();
    fd=open(spec.at("port").get<std::string>().c_str(),O_RDWR|O_NOCTTY|O_NONBLOCK);
    require(fd>=0,"cannot open UART");
    termios opt{};
    if(tcgetattr(fd,&opt)!=0){close(fd);throw std::runtime_error("not a serial port");}
    cfmakeraw(&opt);
    opt.c_cflag|=CLOCAL|CREAD;
    opt.c_cflag&=~(CSTOPB|CRTSCTS);
    cfsetspeed(&opt,B115200);
    if(tcsetattr(fd,TCSANOW,&opt)!=0 || tcflush(fd,TCIFLUSH)!=0){
        close(fd);
        throw std::runtime_error("UART setup failed");
    }
}
Port::~Port(){
    try{command({});}catch(...){}
    close(fd);
}
void Port::send(int kind,const Angles& q){
    static_assert(sizeof(float)==4);
    uint8_t bytes[40]={0xa5,0x5a,uint8_t(kind),uint8_t(n)};
    memcpy(bytes+4,&seq,2);
    if(kind==ARM_TARGET){
        require(q.size()==n,"invalid target size");
        for(unsigned i=0;i<n;i++){
            float a=q[i];
            require(std::isfinite(a),"invalid angle");
            memcpy(bytes+6+4*i,&a,4);
        }
    }
    int len=8+4*n;
    uint16_t crc=arm_crc(bytes,len-2);
    memcpy(bytes+len-2,&crc,2);
    require(write(fd,bytes,len)==len,"UART short write");
}
Angles Port::readAngles(){
    ++seq;
    send(ARM_READ,{});
    double deadline=now()+.025;
    uint8_t bytes[40];
    int len=8+4*n;
    for(int done=0;done<len;){
        pollfd f{fd,POLLIN,0};
        int ms=std::ceil((deadline-now())*1000);
        require(ms>0 && poll(&f,1,ms)>0,"UART timeout");
        int count=read(fd,bytes+done,len-done);
        require(count>0,"UART read error");
        done+=count;
    }
    require(bytes[0]==0xa5 && bytes[1]==0x5a && bytes[2]==ARM_FEEDBACK &&
            bytes[3]==n && (bytes[4]+256*bytes[5])==seq &&
            arm_crc(bytes,len-2)==bytes[len-2]+256*bytes[len-1],"invalid feedback");
    Angles q(n);
    for(unsigned i=0;i<n;i++){
        float a;
        memcpy(&a,bytes+6+4*i,4);
        require(std::isfinite(a),"invalid feedback angle");
        q[i]=a;
    }
    return q;
}
void Port::command(const Angles& goal){
    if(enabled) send(goal.empty()?ARM_HOLD:ARM_TARGET,goal);
}
