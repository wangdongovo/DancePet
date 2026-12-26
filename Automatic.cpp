#include <onnxruntime_cxx_api.h>
#include <vector>
#include <cmath>
#include <cstdio>
#include <algorithm>
#include <string>
#include <array>
using namespace std;
using F=vector<float>;
struct autoPt {float x,y,label;};
struct autoEngine{
 Ort::Env env{ORT_LOGGING_LEVEL_ERROR,"DancePet"};
 Ort::SessionOptions settings;
 Ort::Session enc{nullptr},dec{nullptr},mat{nullptr};
 Ort::MemoryInfo cpu=Ort::MemoryInfo::CreateCpu(OrtArenaAllocator,OrtMemTypeDefault);
 int frame=0;
 vector<autoPt> pts;
 F sam,seq,guide;
 vector<unsigned char> last;
 autoEngine(string path,const float* points,int n){
  settings.SetIntraOpNumThreads(4);settings.SetInterOpNumThreads(1);
  auto load=[&](const char* f){return Ort::Session(env,(path+"/"+f).c_str(),settings);};
  enc=load("vision_encoder.onnx");dec=load("prompt_encoder_mask_decoder.onnx");mat=load("maggie.onnx");
  for(int i=0;i<n;i++)pts.push_back({points[3*i],points[3*i+1],points[3*i+2]});
 }
 template<class T> Ort::Value tensor(vector<T>& x,initializer_list<int64_t> dims){
  return Ort::Value::CreateTensor<T>(cpu,x.data(),x.size(),dims.begin(),dims.size());
 }
 void run(unsigned char* raw,int w,int h,int stride,unsigned char* a){
  auto pixel=[&](int x,int y){return raw+stride*y+4*x;};
  auto norm=[&](float* dst,int W,int H){
   float means[]={.485,.456,.406},stds[]={.229,.224,.225};
   for(int y=0;y<H;y++)for(int x=0;x<W;x++){
    auto p=pixel(int((x+.5)*w/W),int((y+.5)*h/H));
    for(int c=0;c<3;c++)dst[(c*H+y)*W+x]=(p[2-c]/255.f-means[c])/stds[c];
   }
  };
  // Follow positive and negative strokes by local patch matching.
  if(!pts.empty()){
   if(frame)for(auto &p:pts){
    int xx=int(p.x*w),yy=int(p.y*h),bx=0,by=0;
    int step=max(1,w/260),best=10000000;
    for(int dy=-6;dy<=6;dy++)for(int dx=-6;dx<=6;dx++){
     int cost=(dx*dx+dy*dy)*8;
     for(int i=-3;i<=3;i++)for(int j=-3;j<=3;j++){
      int x=clamp(xx+j*step,0,w-1),y=clamp(yy+i*step,0,h-1);
      auto q=pixel(clamp(x+dx*step,0,w-1),clamp(y+dy*step,0,h-1));
      for(int c=0;c<3;c++)cost+=abs(int(q[c])-last[(y*w+x)*3+c]);
     }
     if(cost<best){best=cost;bx=dx;by=dy;}
    }
    if(best<4900){p.x=clamp(p.x+float(bx*step)/w,.01f,.99f);p.y=clamp(p.y+float(by*step)/h,.01f,.99f);}
   }
   last.resize(w*h*3);
   for(int y=0;y<h;y++)for(int x=0;x<w;x++)memcpy(&last[3*(y*w+x)],pixel(x,y),3);
  }
  if(frame%12==0){
   F rgb(3*1024*1024);norm(rgb.data(),1024,1024);
   auto image=tensor(rgb,{1,3,1024,1024});
   const char* name="pixel_values";
   const char* inputs[]={"input_points","input_labels","input_boxes","image_embeddings.0","image_embeddings.1","image_embeddings.2"};
   auto features=enc.Run(Ort::RunOptions{nullptr},&name,&image,1,inputs+3,3);
   int l=w,r=0,t=h,b=0;double sx=0,sy=0,count=0;
   for(int y=0;y<h;y+=4)for(int x=0;x<w;x+=4)if(a[y*w+x]>165){
    l=min(l,x);r=max(r,x);t=min(t,y);b=max(b,y);sx+=x;sy+=y;count++;
   }
   if(count<25){l=0;r=w;t=0;b=h;sx=w/2;sy=h/2;count=1;}
   F xy={float(sx/count/w*1024),float(sy/count/h*1024)};
   vector<int64_t> labels={1};
   for(auto p:pts){xy.push_back(p.x*1024);xy.push_back(p.y*1024);labels.push_back(p.label>0);}
   F box={max(0.f,1024.f*l/w-90),max(0.f,1024.f*t/h-80),min(1023.f,1024.f*r/w+90),min(1023.f,1024.f*b/h+110)};
   int64_t n=labels.size();
   Ort::Value args[]={tensor(xy,{1,1,n,2}),tensor(labels,{1,1,n}),tensor(box,{1,1,4}),std::move(features[0]),std::move(features[1]),std::move(features[2])};
   const char* names[]={"iou_scores","pred_masks"};
   auto pred=dec.Run(Ort::RunOptions{nullptr},inputs,args,6,names,2);
   auto score=pred[0].GetTensorData<float>(),m=pred[1].GetTensorData<float>();
   if(pred[1].GetTensorTypeAndShapeInfo().GetElementCount()!=3*65536)throw runtime_error("SAM dimensions");
   float best=-100;int chosen=0;
   for(int k=0;k<3;k++){
    int both=0,either=0;
    for(int y=0;y<256;y++)for(int x=0;x<256;x++){
     bool p=m[k*65536+y*256+x]>0,q=a[(y*h/256)*w+x*w/256]>128;
     both+=p&&q;either+=p||q;
    }
    float value=score[k]+float(both)/max(1,either);
    for(auto p:pts)if((m[k*65536+min(255,int(p.y*256))*256+min(255,int(p.x*256))]>0)!=(p.label>0))value-=.8;
    if(value>best){best=value;chosen=k;}
   }
   sam.assign(m+chosen*65536,m+(chosen+1)*65536);
  }
  constexpr int W=224,H=384,N=W*H;
  if(frame%4==0){
   if(seq.empty())seq.resize(12*N);
   memmove(seq.data(),seq.data()+4*N,8*N*sizeof(float));
   norm(seq.data()+8*N,W,H);
   for(int y=0;y<H;y++)for(int x=0;x<W;x++){
    int v=a[(y*h/H)*w+x*w/W];
    seq[11*N+y*W+x]=(sam[(y*256/H)*256+x*256/W]>0 || v>180);
   }
   if(!frame)for(int i=0;i<2;i++)copy_n(seq.data()+8*N,4*N,seq.data()+i*4*N);
   auto frames=tensor(seq,{3,4,H,W});
   const char* in="frames",*out="alpha";
   auto result=mat.Run(Ort::RunOptions{nullptr},&in,&frames,1,&out,1);
   auto p=result[0].GetTensorData<float>()+2*48*28;
   guide.assign(p,p+48*28);
  }
  for(int y=0;y<h;y++)for(int x=0;x<w;x++){
   int i=y*w+x;
   float v=a[i],s=sam[(y*256/h)*256+x*256/w],g=guide[(y*48/h)*28+x*28/w];
   if(!isfinite(g))g=.5;
   float weight=1.f-.065f*(frame%12);
   float support=clamp(s*.22f,-1.f,1.f)*weight;
   if(v>15 && v<246)v+=support*60+(g-.5f)*68;
   if(s>1.4f && g>.7f && frame%12<5)v=max(v,180.f);
   if(s< -2 && g<.12f && v<225)v*=.6;
   for(auto p:pts){
    float dx=(x-p.x*w)/min(w,h),dy=(y-p.y*h)/min(w,h);
    float blend=clamp((.045f-sqrtf(dx*dx+dy*dy))/.016f,0.f,1.f);
    v=v*(1-blend)+(p.label>0?255:0)*blend;
   }
   a[i]=clamp(v,0.f,255.f);
  }
  frame++;
 }
};
extern "C" void* autodpCreate(const char* path,const float* pts,int n,char* msg){
 try{return new autoEngine(path,pts,n);}catch(const exception& e){snprintf(msg,512,"%s",e.what());return nullptr;}
}
extern "C" int autodpRun(void* e,unsigned char* p,int w,int h,int stride,unsigned char* a,char* msg){
 try{static_cast<autoEngine*>(e)->run(p,w,h,stride,a);return 1;}catch(const exception& err){snprintf(msg,512,"%s",err.what());return 0;}
}
extern "C" void autodpFree(void* e){delete static_cast<autoEngine*>(e);}
extern "C" void autotouchUp(void* engine,int w,int h,unsigned char* a){
 for(auto p:static_cast<autoEngine*>(engine)->pts){
  float radius=.026f*min(w,h);
  int cx=p.x*w,cy=p.y*h;
  for(int y=max(2,int(cy-radius));y<min(h-2,int(cy+radius+1));y++)
   for(int x=max(2,int(cx-radius));x<min(w-2,int(cx+radius+1));x++){
    auto &v=a[y*w+x];
    float weight=clamp((radius-hypotf(float(x-cx),float(y-cy)))/max(1.f,radius*.35f),0.f,1.f);
    v=uint8_t(v*(1-weight)+(p.label>0?255:0)*weight);
   }
 }
}

#include <vector>
#include <cmath>
#include <algorithm>
#include <cstdint>
using namespace std;
struct autoCleaner {
 vector<float> score,coverage;
 int lastCrown=-1;
 vector<unsigned char> prev;
 vector<float> hist;
};
extern "C" void* autocleanMake(){return new autoCleaner();}
extern "C" void autocleanFree(void* p){delete (autoCleaner*)p;}
extern "C" void autocleanRun(void* obj,const unsigned char* src,int w,int h,int stride,unsigned char* alpha){
 auto &state=*(autoCleaner*)obj;
 int f=max(1,min(w,h)/245),W=w/f,H=h/f,N=W*H;
 vector<int> keys(N),fg(4096),bg(4096),dist(N,9999);
 vector<unsigned char> pixels(N*3),mask(N);
 bool warm=state.score.size()==N;
 if(!warm){state.hist.assign(4096,0);state.score.resize(N);}
 for(int y=0;y<H;y++)for(int x=0;x<W;x++){
  int i=y*W+x,X=x*f+f/2,Y=y*f+f/2;
  const auto* p=src+Y*stride+X*4;
  for(int c=0;c<3;c++)pixels[i*3+c]=p[c];
  int k=keys[i]=(p[0]>>4)*256+(p[1]>>4)*16+(p[2]>>4);
  if(alpha[Y*w+X]>100){fg[k]++;dist[i]=0;}else bg[k]++;
 }
 for(int i=0;i<N;i++){
  if(i>=W)dist[i]=min(dist[i],dist[i-W]+1);
  if(i%W)dist[i]=min(dist[i],dist[i-1]+1);
 }
 for(int i=N-1;i>=0;i--){
  if(i+W<N)dist[i]=min(dist[i],dist[i+W]+1);
  if(i%W<W-1)dist[i]=min(dist[i],dist[i+1]+1);
 }
 for(int k=0;k<4096;k++){
  float a=0,b=0;
  for(int z=-1;z<=1;z++)for(int j=-1;j<=1;j++)for(int l=-1;l<=1;l++){
   int x=(k&15)+l,y=((k>>4)&15)+j,v=(k>>8)+z;
   if(min({x,y,v})<0||max({x,y,v})>15)continue;
   int idx=v*256+y*16+x,weight=(!z&&!j&&!l)?6:1;
   a+=fg[idx]*weight;b+=bg[idx]*weight;
  }
  float likelihood=(a+5)/(a+b+10);
  state.hist[k]=warm?.89f*state.hist[k]+.11f*likelihood:likelihood;
 }
 vector<int> q;
 for(int i=0;i<N;i++){
  float prob=state.hist[keys[i]];
  float v=dist[i]==0?(.28f+.72f*prob):(prob-.09f);
  if(dist[i]>W*.38f)v=0;
  int light=min({pixels[3*i],pixels[3*i+1],pixels[3*i+2]});
  if(dist[i]>0 && dist[i]<W*.35f && light>143 && prob>.18f)v=max(v,.82f);
  if(dist[i]>0 && prob>.15f && light>120 && pixels[3*i+2]>153 && dist[i]<W*.18f)v=max(v,.72f);
  if(warm){
   int d=0;for(int c=0;c<3;c++)d=max(d,abs(int(pixels[3*i+c])-state.prev[3*i+c]));
   float weight=.85f*max(0.f,1-d/56.f);
   v=v*(1-weight)+state.score[i]*weight;
  }
  state.score[i]=v;
  if(v>.51f)mask[i]=1;
 }

 vector<int> best;
 for(int i=0;i<N;i++)if(mask[i]==1){
  q.clear();q.push_back(i);mask[i]=2;
  for(size_t j=0;j<q.size();j++){
   int k=q[j];
   for(int p:{k-W,k+W,k-1,k+1})if(p>=0&&p<N&&mask[p]==1&&abs(k%W-p%W)<=1){mask[p]=2;q.push_back(p);}
  }
  if(q.size()>best.size())q.swap(best);
 }
 if(best.empty()){fill(alpha,alpha+w*h,0);return;}
 fill(mask.begin(),mask.end(),0);
 for(int i:best)mask[i]=1;
 // Fill only enclosed pinholes, never the open space around the silhouette.
 for(int i=0;i<N;i++)if(!mask[i]){
  bool exterior=false;q.clear();q.push_back(i);mask[i]=2;
  for(size_t j=0;j<q.size();j++){
   int k=q[j];
   if(k<W||k>=N-W||k%W==0||k%W==W-1)exterior=true;
   for(int p:{k-W,k+W,k-1,k+1})if(p>=0&&p<N&&!mask[p]&&abs(k%W-p%W)<=1){mask[p]=2;q.push_back(p);}
  }
  if(!exterior&&q.size()<N/150)for(int k:q)mask[k]=1;
 }
 // Find short desaturated extensions outside a coherent hair edge.
 // Use relative channel differences, independent of the actual hair hue.
 auto chroma=[&](int i,int c){return int(pixels[3*i+c])-int(pixels[3*i+(c+1)%3]);};
 vector<unsigned char> remove(N);
 int crown=H;
 for(int y=0;y<H/2;y++){
  int run=0;
  for(int x=0;x<W;x++){
   run=mask[y*W+x]==1?run+1:0;
   if(run>W*.29f){crown=y;break;}
  }
  if(crown!=H)break;
 }
 if(warm && state.lastCrown>=0 && abs(crown-state.lastCrown)<H/12)
   crown=(3*state.lastCrown+crown+2)/4;
 state.lastCrown=crown;
 for(int y=max(2,crown+W/12);y<min(H/2,crown+W*2/3);y++)for(int side:{1,-1}){
  int start=side==1?0:W-1;
  while(start>=0&&start<W&&mask[y*W+start]!=1)start+=side;
  if(start<0||start>=W)continue;
  int span=min(W/10,side>0?W-start:start+1);
  for(int n=2;n+5<span;n++){
   int i=y*W+start+n*side;
   if(mask[i]!=1)continue;
   int c=0;
   for(int k=1;k<3;k++)if(abs(chroma(i,k))>abs(chroma(i,c)))c=k;
   int sign=chroma(i,c)>0?1:-1;
   if(sign*chroma(i,c)<19)continue;
   int stable=0;
   for(int j=0;j<6;j++)stable+=mask[i+j*side]==1&&sign*chroma(i+j*side,c)>15;
   if(stable<5)continue;
   int local=0;
   for(int r=-3;r<=3;r++)for(int t=1;t<=6;t++){
    int j=i+r*W+t*side;
    if(j>=0&&j<N&&mask[j]==1&&sign*chroma(j,c)>14)local++;
   }
   if(local<31)continue;
   int neutral=0,texture=0,opposite=0;
   for(int j=1;j<=n;j++){
    int q=i-j*side;
    int sat=max({abs(chroma(q,0)),abs(chroma(q,1)),abs(chroma(q,2))});
    neutral+=sat<26;
    opposite+=chroma(q,c)*sign < -19;
    texture+=abs(int(pixels[q*3+1])-int(pixels[(q+side)*3+1]))>19;
   }
   if((neutral*3>=n*2 || (neutral*2>=n && texture>=2)) && opposite*2<n+2){
    for(int j=1;j<=n;j++)remove[i-j*side]=1;
   }
   break;
  }
 }
 for(int i=2*W;i<N-2*W;i++)if((remove[i]+remove[i-W]+remove[i+W]+remove[i-2*W]+remove[i+2*W]>=3))mask[i]=2;
 // Remove small detached components after trimming, without losing
 // separated hands or ornaments which have appreciable area.
 vector<unsigned char> visited(N);
 for(int i=0;i<N;i++)if(mask[i]==1&&!visited[i]){
  q.clear();q.push_back(i);visited[i]=1;
  for(size_t j=0;j<q.size();j++){
   int k=q[j];
   for(int p:{k-W,k+W,k-1,k+1})if(p>=0&&p<N&&mask[p]==1&&!visited[p]&&abs(k%W-p%W)<=1){visited[p]=1;q.push_back(p);}
  }
  if(q.size()<max(8,N/2400))for(int k:q)mask[k]=2;
 }

 vector<float> smooth(N);
 for(int i=0;i<N;i++){
  int tot=0;
  for(int r=-1;r<=1;r++)for(int c=-1;c<=1;c++){
   int k=clamp(i/W+r,0,H-1)*W+clamp(i%W+c,0,W-1);
   if(mask[k]==1)tot+=(r?1:2)*(c?1:2);
  }
  smooth[i]=clamp((tot-4)*.125f,0.f,1.f);
 }
 // Suppress narrow spikes with a second local coverage pass. Reuse
 // previous coverage only where the source color stayed nearly constant.
 vector<float> refined(N);
 for(int i=0;i<N;i++){
  float sum=0;
  for(int dy=-1;dy<=1;dy++)for(int dx=-1;dx<=1;dx++){
   int j=clamp(i/W+dy,0,H-1)*W+clamp(i%W+dx,0,W-1);
   sum+=smooth[j];
  }
  float v=clamp((sum/9-.19f)/.62f,0.f,1.f);
  if(warm&&state.coverage.size()==N){
    int delta=0;
    for(int c=0;c<3;c++)delta=max(delta,abs(int(pixels[i*3+c])-state.prev[i*3+c]));
    float weight=.72f*max(0.f,1.f-delta/32.f);
    v+=weight*(state.coverage[i]-v);
  }
  refined[i]=v;
 }
 state.coverage=refined;
 state.prev.swap(pixels);
 smooth.swap(refined);
 for(int y=0;y<h;y++)for(int x=0;x<w;x++){
  float u=clamp((x+.5f)/f-.5f,0.f,float(W-1)),v=clamp((y+.5f)/f-.5f,0.f,float(H-1));
  int X=min(int(u),W-2),Y=min(int(v),H-2);u-=X;v-=Y;
  auto p=smooth.data()+Y*W+X;
  float a=(p[0]*(1-u)+p[1]*u)*(1-v)+(p[W]*(1-u)+p[W+1]*u)*v;
  alpha[y*w+x]=min({x,y,w-1-x,h-1-y})<2?0:uint8_t(a*255+.5f);
 }
}
