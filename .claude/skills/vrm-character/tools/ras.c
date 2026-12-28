// 小さなラスタライザ: アプリと同じ条件(アンチエイリアスなし, ミップマップ三線形, MToonの明暗の境目, 半透明は奥行きを書かない)
#include <math.h>
#include <stdlib.h>
#include <string.h>
typedef struct{int n;int w[14],h[14];float*d[14];int ch;}Tex;
Tex* tex_new(const float*src,int w,int h,int ch){Tex*t=calloc(1,sizeof(Tex));t->ch=ch;t->w[0]=w;t->h[0]=h;t->d[0]=malloc(sizeof(float)*w*h*ch);memcpy(t->d[0],src,sizeof(float)*w*h*ch);int i=0;
 while((t->w[i]>1||t->h[i]>1)&&i<13){int W=t->w[i],H=t->h[i],a=W>1?W/2:1,b=H>1?H/2:1;float*s=t->d[i],*o=malloc(sizeof(float)*a*b*ch);
  for(int y=0;y<b;y++)for(int x=0;x<a;x++)for(int c=0;c<ch;c++){int x0=x*W/a,x1=W>1?x0+1:x0,y0=y*H/b,y1=H>1?y0+1:y0;o[(y*a+x)*ch+c]=.25f*(s[(y0*W+x0)*ch+c]+s[(y0*W+x1)*ch+c]+s[(y1*W+x0)*ch+c]+s[(y1*W+x1)*ch+c]);}
  i++;t->w[i]=a;t->h[i]=b;t->d[i]=o;}t->n=i+1;return t;}
void tex_free(Tex*t){if(!t)return;for(int i=0;i<t->n;i++)free(t->d[i]);free(t);}
static void bil(Tex*t,int l,float u,float v,float*o,int cl){int W=t->w[l],H=t->h[l],ch=t->ch;float x=u*W-.5f,y=v*H-.5f;int xi=(int)floorf(x),yi=(int)floorf(y);float fx=x-xi,fy=y-yi;
#define WR(a,n) (cl?((a)<0?0:(a)>=(n)?(n)-1:(a)):(((a)%(n)+(n))%(n)))
 int x0=WR(xi,W),x1=WR(xi+1,W),y0=WR(yi,H),y1=WR(yi+1,H);float*d=t->d[l];for(int c=0;c<ch;c++)o[c]=(d[(y0*W+x0)*ch+c]*(1-fx)+d[(y0*W+x1)*ch+c]*fx)*(1-fy)+(d[(y1*W+x0)*ch+c]*(1-fx)+d[(y1*W+x1)*ch+c]*fx)*fy;}
static void smp(Tex*t,float u,float v,const float*g,float*o,int cl){float a=hypotf(g[0]*t->w[0],g[1]*t->h[0]),b=hypotf(g[2]*t->w[0],g[3]*t->h[0]),r=a>b?a:b;float l=r>1?log2f(r):0;if(l>t->n-1)l=t->n-1;int i=(int)l;float f=l-i;float p[4],q[4];bil(t,i,u,v,p,cl);if(f>0&&i+1<t->n){bil(t,i+1,u,v,q,cl);for(int c=0;c<t->ch;c++)p[c]=p[c]*(1-f)+q[c]*f;}for(int c=0;c<t->ch;c++)o[c]=p[c];}
// V: 画面x,y,奥行き(小さいほど手前),1/w  UV: 2  N: 3(ワールド)  VD: 視線(面から目へ)3
void draw(float*img,float*zb,int W,int H,const float*V,const float*UV,const float*N,const float*VD,const int*T,int nt,Tex*bc,Tex*ss,float ssc,Tex*rm,const float*M,int mode,int cull,int cl,int zw){
 // M: 0-2 shade色 3 shift 4 toony 5-7 light 8-10 rim色 11 rim強さ 12 rim lift 13 cutoff 14 outline? 15-17 outline色
 for(int k=0;k<nt;k++){const int*t=T+3*k;const float*a=V+4*t[0],*b=V+4*t[1],*c=V+4*t[2];float A=(b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0]);if(A==0||!(A==A))continue; // y下向き: 表は A<0
  int back=A>0;if(cull==1&&back)continue;if(cull==2&&!back)continue;
  int x0=(int)floorf(fminf(a[0],fminf(b[0],c[0]))),x1=(int)ceilf(fmaxf(a[0],fmaxf(b[0],c[0]))),y0=(int)floorf(fminf(a[1],fminf(b[1],c[1]))),y1=(int)ceilf(fmaxf(a[1],fmaxf(b[1],c[1])));if(x0<0)x0=0;if(y0<0)y0=0;if(x1>=W)x1=W-1;if(y1>=H)y1=H-1;
  float iA=1/A;float wx[3],wy[3];wx[0]=(b[1]-c[1])*iA;wy[0]=(c[0]-b[0])*iA;wx[1]=(c[1]-a[1])*iA;wy[1]=(a[0]-c[0])*iA;wx[2]=-wx[0]-wx[1];wy[2]=-wy[0]-wy[1];
  for(int y=y0;y<=y1;y++)for(int x=x0;x<=x1;x++){float px=x+.5f,py=y+.5f;float w[3];w[1]=((px-a[0])*wx[1]+(py-a[1])*wy[1]);w[2]=((px-a[0])*wx[2]+(py-a[1])*wy[2]);w[0]=1-w[1]-w[2];
   if(w[0]<0||w[1]<0||w[2]<0)continue;if((w[0]==0||w[1]==0||w[2]==0)&&0)continue;
   float z=w[0]*a[2]+w[1]*b[2]+w[2]*c[2];int i=y*W+x;if(z>=zb[i])continue;
   float iw=w[0]*a[3]+w[1]*b[3]+w[2]*c[3];float q[3]={w[0]*a[3]/iw,w[1]*b[3]/iw,w[2]*c[3]/iw};
   float uv[2]={0,0},n[3]={0,0,0},vd[3]={0,0,0};for(int j=0;j<3;j++){for(int c_=0;c_<2;c_++)uv[c_]+=q[j]*UV[2*t[j]+c_];for(int c_=0;c_<3;c_++){n[c_]+=q[j]*N[3*t[j]+c_];vd[c_]+=q[j]*VD[3*t[j]+c_];}}
   float g[4];{ // 微分
    float du[2]={0,0},dv[2]={0,0};float ix=0,iy=0;for(int j=0;j<3;j++){float wj=(j==0?a:j==1?b:c)[3];ix+=wx[j]*wj;iy+=wy[j]*wj;du[0]+=wx[j]*wj*UV[2*t[j]];du[1]+=wy[j]*wj*UV[2*t[j]];dv[0]+=wx[j]*wj*UV[2*t[j]+1];dv[1]+=wy[j]*wj*UV[2*t[j]+1];}
    g[0]=(du[0]-uv[0]*ix)/iw;g[1]=(dv[0]-uv[1]*ix)/iw;g[2]=(du[1]-uv[0]*iy)/iw;g[3]=(dv[1]-uv[1]*iy)/iw;}
   float col[4];smp(bc,uv[0],uv[1],g,col,cl);float al=mode==0?1:col[3];if(mode==1){if(al<M[13])continue;al=1;}
   float o[3];if(M[14]>0){o[0]=M[15];o[1]=M[16];o[2]=M[17];}
   else{float nl=sqrtf(n[0]*n[0]+n[1]*n[1]+n[2]*n[2]);if(back)nl=-nl;for(int j=0;j<3;j++)n[j]/=nl;float d=n[0]*M[5]+n[1]*M[6]+n[2]*M[7]+M[3];if(ss){float s[4];smp(ss,uv[0],uv[1],g,s,cl);d+=s[0]*ssc;}float lo=-1+M[4],hi=1-M[4];float s=(d-lo)/(hi-lo+1e-9f);s=s<0?0:s>1?1:s;for(int j=0;j<3;j++)o[j]=col[j]*(M[j]*(1-s)+s);
    if(rm){float r[4];smp(rm,uv[0],uv[1],g,r,cl);float l=sqrtf(vd[0]*vd[0]+vd[1]*vd[1]+vd[2]*vd[2]);float nv=(n[0]*vd[0]+n[1]*vd[1]+n[2]*vd[2])/l;float f=1-nv+M[12];f=f<0?0:f>1?1:f;f=powf(f,M[11]);for(int j=0;j<3;j++)o[j]+=f*M[8+j]*r[0];}}
   for(int j=0;j<3;j++)img[4*i+j]=img[4*i+j]*(1-al)+o[j]*al;img[4*i+3]=img[4*i+3]*(1-al)+al;if(mode!=2||zw)zb[i]=z;}}}

// 番号の絵: 一番手前の三角形の番号 I[k] を ib に、奥行き(大きいほど手前)を zb に書く。P: 画面x,y,奥行き
void raster_id(const double*P,const int*T,const int*I,int nt,double*zb,int*ib,int h,int w){for(int t=0;t<nt;t++){const double*a=P+3*T[3*t],*b=P+3*T[3*t+1],*c=P+3*T[3*t+2];double d=(b[0]-a[0])*(c[1]-a[1])-(c[0]-a[0])*(b[1]-a[1]);if(fabs(d)<1e-12)continue;
int x0=fmax(ceil(fmin(a[0],fmin(b[0],c[0]))-.5),0),x1=fmin(floor(fmax(a[0],fmax(b[0],c[0]))-.5),w-1),y0=fmax(ceil(fmin(a[1],fmin(b[1],c[1]))-.5),0),y1=fmin(floor(fmax(a[1],fmax(b[1],c[1]))-.5),h-1);
for(int y=y0;y<=y1;y++)for(int x=x0;x<=x1;x++){double u=x+.5,v=y+.5,s=((u-a[0])*(c[1]-a[1])-(c[0]-a[0])*(v-a[1]))/d,r=((b[0]-a[0])*(v-a[1])-(u-a[0])*(b[1]-a[1]))/d;if(s>=-1e-9&&r>=-1e-9&&s+r<=1+1e-9){double z=a[2]+s*(b[2]-a[2])+r*(c[2]-a[2]);if(z>zb[y*w+x]){zb[y*w+x]=z;ib[y*w+x]=I[t];}}}}}
