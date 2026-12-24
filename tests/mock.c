#include <stdint.h>
#include <string.h>
typedef struct { uint32_t width,height; int32_t pitch,pixelFormat,componentType; uint8_t pix,comp,n,planar,gpu,color,res[2]; void *pixels,*del,*proc; uint64_t bytes; } Image;
typedef struct { float x,y,w,h; } Rect;
typedef struct { Rect *boxes; uint8_t n,max; } Boxes;
_Static_assert(sizeof(Image)==64,"image ABI");
_Static_assert(sizeof(Boxes)==16,"boxes ABI");
static Boxes *b;static float *ex,*rot;static Image *input;
const char *NvCV_GetErrorStringFromCode(int e){return "mock";}
int NvAR_GetVersion(uint32_t*v){*v=0x00080700;return 0;}
int NvAR_Create(const char *s,void **p){if(strcmp(s,"FaceExpressions"))return -1;*p=(void*)1;return 0;}
int NvAR_Destroy(void*p){return 0;}
int NvAR_CudaStreamCreate(void**p){*p=(void*)2;return 0;}
int NvAR_CudaStreamDestroy(void*p){return 0;}
int NvAR_Load(void*p){return 0;}
int NvAR_SetString(void*p,const char*k,const char*v){return 0;}
int NvAR_SetCudaStream(void*p,const char*k,void*v){return 0;}
int NvAR_SetU32(void*p,const char*k,uint32_t v){return 0;}
int NvAR_GetU32(void*p,const char*k,uint32_t*v){*v=53;return 0;}
int NvAR_SetObject(void*p,const char*k,void*v,uint32_t len){
if(strstr(k,"BoundingBoxes")){if(len!=sizeof(Boxes))return -1;b=v;}
else if(strstr(k,"Output_Pose")&&!strstr(k,"Translation")){if(len!=16)return -1;rot=v;}
else if(strstr(k,"Input_Image")){if(len!=sizeof(Image))return -1;input=v;}
return 0;
}
int NvAR_SetF32Array(void*p,const char*k,float*v,int n){if(strstr(k,"ExpressionCoefficients")){if(n!=53)return -1;ex=v;}return 0;}
int NvCVImage_Alloc(Image*i,uint32_t w,uint32_t h,int f,int t,uint32_t l,uint32_t m,uint32_t a){i->width=w;i->height=h;i->pitch=3*w;return 0;}
int NvCVImage_Init(Image*i,uint32_t w,uint32_t h,int pitch,void*pix,int f,int t,uint32_t l,uint32_t m){i->width=w;i->height=h;i->pitch=pitch;i->pixels=pix;return 0;}
void NvCVImage_Dealloc(Image*i){}
int NvCVImage_Transfer(Image*s,Image*d,float scale,void*stream,Image*temp){d->pixels=s->pixels;return 0;}
int NvAR_Run(void*p){if(!b||!ex||!rot||!input||!input->pixels)return -1;
if(((uint8_t*)input->pixels)[0]==0){b->n=0;return 0;}
b->boxes[0]=(Rect){1,2,10,12};b->n=1;ex[10]=.85;rot[3]=1;return 0;}
