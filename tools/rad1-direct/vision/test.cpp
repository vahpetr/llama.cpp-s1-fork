#include "mm/media.h"
#include <iostream>
#include <iterator>
int main() {
    std::vector<uint8_t> data(std::istreambuf_iterator<char>(std::cin), {});
    rad::mm::Frame frame;
    std::string why;
    if(!rad::mm::decoder_available() || rad::mm::decode_image(data.data(), data.size(), 4096, &frame, &why) != 0) {
        std::cerr << why << "\n"; return 1;
    }
    std::cout << rad::mm::decoder_version() << " " << frame.w << "x" << frame.h << "\n";
    if(frame.w!=32 || frame.h!=32 || frame.rgb.size()!=3072) return 2;
    for(size_t i=0;i<frame.rgb.size();i+=3)
        if(frame.rgb[i]<240 || frame.rgb[i+1]>10 || frame.rgb[i+2]>10) return 3;
}
