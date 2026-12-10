#include "npz.hpp"
#include <fstream>
#include <stdexcept>
#include <regex>
#include <cstring>
#include <limits>
#include <zlib.h>
namespace {
using Bytes=std::vector<unsigned char>;
unsigned read(const Bytes& b,size_t i,unsigned n){
 if(i>b.size()||n>b.size()-i)throw std::runtime_error("Truncated archive");
 unsigned v=0;for(unsigned j=0;j<n;j++)v|=unsigned(b[i+j])<<(8*j);return v;
}
Array parse(const Bytes& b){
 if(b.size()<10 || memcmp(b.data(),"\x93NUMPY",6)||b[7]!=0||(b[6]!=1&&b[6]!=2))throw std::runtime_error("Unsupported NPY header");
 size_t base=b[6]==1?10:12,end=base+read(b,8,base-8);
 if(end>b.size())throw std::runtime_error("NPY bounds");
 std::string h((char*)b.data()+base,end-base);std::smatch m;
 if(h.find("'fortran_order': False")==std::string::npos||!std::regex_search(h,m,std::regex("'descr': '(<[if][48])'")))throw std::runtime_error(h);
 Array a;a.dtype=m[1];
 if(!std::regex_search(h,m,std::regex("'shape': \\(([^)]*)\\)")))throw std::runtime_error(h);
 std::string dims=m[1];std::regex n("[0-9]+");size_t bytes=a.dtype.back()-'0';
 for(auto i=std::sregex_iterator(dims.begin(),dims.end(),n);i!=std::sregex_iterator();++i){
  auto v=std::stoull(i->str());if(v && bytes>std::numeric_limits<size_t>::max()/v)throw std::runtime_error("Overflow");bytes*=v;a.shape.push_back(v);
 }
 if(bytes!=b.size()-end)throw std::runtime_error("NPY shape mismatch");a.data.assign(b.begin()+end,b.end());return a;
}
}
Arrays load_npz(const std::string& path){
 std::ifstream f(path,std::ios::binary);if(!f)throw std::runtime_error(path);
 Bytes b((std::istreambuf_iterator<char>(f)),{});if(b.size()<22)throw std::runtime_error("Short zip");
 size_t e=b.size()-22;while(read(b,e,4)!=0x06054b50){if(!e||b.size()-e>65557)throw std::runtime_error("ZIP directory missing");--e;}
 Arrays result;size_t p=read(b,e+16,4);
 for(unsigned i=0;i<read(b,e+10,2);i++){
  if(read(b,p,4)!=0x02014b50)throw std::runtime_error("ZIP directory");
  auto crc=read(b,p+16,4),compressed=read(b,p+20,4),sz=read(b,p+24,4),nl=read(b,p+28,2),method=read(b,p+10,2);size_t l=read(b,p+42,4);
  if(p+46+nl>b.size()||read(b,l,4)!=0x04034b50)throw std::runtime_error("ZIP member");
  size_t raw=l+30+read(b,l+26,2)+read(b,l+28,2);
  if(raw>b.size()||compressed>b.size()-raw||sz>1024u*1024*1024)throw std::runtime_error("ZIP bounds");
  std::string name((char*)b.data()+p+46,nl);Bytes buf(sz);
  if(method==0&&compressed==sz)std::memcpy(buf.data(),b.data()+raw,sz);
  else if(method==8){
   z_stream s{};s.next_in=b.data()+raw;s.avail_in=compressed;s.next_out=buf.data();s.avail_out=sz;
   if(inflateInit2(&s,-MAX_WBITS)!=Z_OK)throw std::runtime_error("inflateInit");
   int rc=inflate(&s,Z_FINISH);inflateEnd(&s);if(rc!=Z_STREAM_END||s.total_out!=sz)throw std::runtime_error("inflate");
  }else throw std::runtime_error("Unsupported ZIP method");
  if(crc32(0,buf.data(),sz)!=crc||name.size()<5||name.substr(name.size()-4)!=".npy")throw std::runtime_error("Invalid NPZ member");
  if(!result.emplace(name.substr(0,name.size()-4),parse(buf)).second)throw std::runtime_error("Duplicate NPY");
  p+=46+nl+read(b,p+30,2)+read(b,p+32,2);
 }
 return result;
}
