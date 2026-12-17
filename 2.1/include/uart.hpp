#pragma once
#include "control.hpp"
#include "cboard.h"
#include <chrono>
inline double now(){
    using namespace std::chrono;
    return duration<double>(steady_clock::now().time_since_epoch()).count();
}
class Port {
    int fd=-1;
    unsigned n;
    uint16_t seq=0;
    bool enabled;
    void send(int kind,const Angles& q);
public:
    Port(const Json& spec,bool enable);
    ~Port();
    Port(const Port&)=delete;
    Port& operator=(const Port&)=delete;
    Angles readAngles();
    void command(const Angles& goal);
};
