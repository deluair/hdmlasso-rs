// Binary CSC Gaussian elastic net. Read little-endian u32 arrays on a LE host.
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
static uint32_t *read_words(FILE *f, size_t n) {
    uint32_t *a = malloc(sizeof(*a)*n);
    if (!a || fread(a,sizeof(*a),n,f)!=n) exit(2);
    return a;
}
int main(int argc,char **argv) {
    if(argc!=2) return 2;
    FILE *f=fopen(argv[1],"rb");
    if(!f) return 2;
    uint32_t *dims=read_words(f,2), n=dims[0], p=dims[1];
    uint32_t *ptr=read_words(f,p+1), *row=read_words(f,ptr[p]), *labels=read_words(f,n);
    fclose(f);
    double *y=malloc(n*sizeof(double)), *r=malloc(n*sizeof(double)), *b=malloc(p*sizeof(double));
    for(size_t i=0;i<n;i++) y[i]=2.0*labels[i]-1;
    for(int run=0;run<10;run++) {
        double start=now();
        memcpy(r,y,n*sizeof(double));
        memset(b,0,p*sizeof(double));
        int iter=0;
        double delta;
        do {
            delta=0;
            for(uint32_t j=0;j<p;j++) {
                double h=fmax((double)(ptr[j+1]-ptr[j])/n,1e-14);
                double dot=0;
                for(uint32_t i=ptr[j];i<ptr[j+1];i++) dot+=r[row[i]];
                double z=b[j]*h+dot/n;
                double next=copysign(fmax(fabs(z)-0.02,0),z)/(h+0.06);
                double d=next-b[j];
                if(d!=0) for(uint32_t i=ptr[j];i<ptr[j+1];i++) r[row[i]]-=d;
                b[j]=next;
                delta=fmax(delta,fabs(d));
            }
            if(++iter>20000) return 3;
        } while(delta>1e-9);
        double seconds=now()-start;
        if(run) {
            printf("%.12g %d [",seconds,iter);
            for(uint32_t j=0;j<p;j++) printf("%s%.17g",j?",":"",b[j]);
            puts("]");
        }
    }
    free(dims);free(ptr);free(row);free(labels);free(y);free(r);free(b);
}
