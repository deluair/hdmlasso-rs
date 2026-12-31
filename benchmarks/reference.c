// Cyclic Gaussian elastic net on the same little-endian CSC as Rust.
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <math.h>
#include <time.h>
#include <string.h>

static double now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + 1e-9*t.tv_nsec;
}
static void *read_array(FILE *f, size_t n, size_t width) {
    void *a = calloc(n,width);
    if (!a || fread(a,width,n,f)!=n) exit(2);
    return a;
}
int main(int argc,char **argv) {
    if(argc!=2) return 2;
    FILE *f=fopen(argv[1],"rb");
    if(!f) return 2;
    uint32_t *dims=read_array(f,2,4), n=dims[0], p=dims[1];
    uint32_t *ptr=read_array(f,p+1,4), *row=read_array(f,ptr[p],4);
    double *restrict x=read_array(f,ptr[p],8), *y=read_array(f,n,8);
    fclose(f);
    double *restrict r=malloc(n*sizeof(double)), *b=malloc(p*sizeof(double)), *h=malloc(p*sizeof(double));
    if (!r || !b || !h) return 2;
    for(int run=0;run<10;run++) {
        double start=now();
        memcpy(r,y,n*sizeof(double));
        memset(b,0,p*sizeof(double));
        for(uint32_t j=0;j<p;j++) {
            double ss=0;
            for(uint32_t i=ptr[j];i<ptr[j+1];i++) ss+=x[i]*x[i];
            h[j]=fmax(ss/n,1e-14);
        }
        int iter=0;
        double delta;
        do {
            delta=0;
            for(uint32_t j=0;j<p;j++) {
                uint32_t a=ptr[j], end=ptr[j+1];
                if(a==end) continue;
                int contiguous=row[end-1]-row[a]==end-a-1;
                double dot=0;
                if(contiguous) {
                    const double *z=r+row[a];
                    double partial[4]={0};
                    uint32_t i=a;
                    for(;end-i>=4;i+=4)
                        for(int k=0;k<4;k++) partial[k]+=x[i+k]*z[i+k-a];
                    for(int k=0;k<4;k++) dot+=partial[k];
                    for(;i<end;i++) dot+=x[i]*z[i-a];
                } else {
                    for(uint32_t i=a;i<end;i++) dot+=x[i]*r[row[i]];
                }
                double z=b[j]*h[j]+dot/n;
                double next=copysign(fmax(fabs(z)-0.00015,0),z)/(h[j]+0.00045);
                double d=next-b[j];
                if(d!=0) {
                    if(contiguous) {
                        double *v=r+row[a];
                        for(uint32_t i=a;i<end;i++) v[i-a]-=x[i]*d;
                    } else {
                        for(uint32_t i=a;i<end;i++) r[row[i]]-=x[i]*d;
                    }
                }
                b[j]=next;
                delta=fmax(delta,fabs(d));
            }
            if(++iter>20000) return 3;
        } while(delta>1e-12);
        double seconds=now()-start;
        if(run) {
            printf("%.12g %d [",seconds,iter);
            for(uint32_t j=0;j<p;j++) printf("%s%.17g",j?",":"",b[j]);
            puts("]");
        }
    }
    free(dims);free(ptr);free(row);free(x);free(y);free(r);free(b);free(h);
}
