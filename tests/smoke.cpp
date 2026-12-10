extern "C" int run_smoke(const char*,const char*,const char*);
int main(int argc,char** argv){return argc==4?run_smoke(argv[1],argv[2],argv[3]):2;}
