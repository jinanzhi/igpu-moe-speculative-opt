"""Run in an x64 MSVC developer shell. Pass the CMake build directory and optionally the checked-out source root."""
import pathlib, subprocess, sys, tempfile
P = pathlib.Path
root = P(sys.argv[2]).resolve() if len(sys.argv)>2 else P(__file__).resolve().parent / "llama.cpp"
build = P(sys.argv[1]).resolve()
lib = build / "ggml/src"
code = (root / "src/llama-adapter.cpp").read_text(encoding="utf-8")
body = code.split("ggml_tensor * layer_dir = tensor_for(il);",1)[1].split("\n}\n",1)[0]
assert "ggml_sum_rows" in body and "project_alpha" in body
test = r"""
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-vulkan.h"
#include <cmath>
#include <vector>
#include <cstdio>
#include <algorithm>
static ggml_tensor * project(ggml_context * ctx, ggml_tensor * cur, ggml_tensor * layer_dir, float project_alpha) {
""" + body + r"""
}
int main() {
    setbuf(stdout,nullptr);
    if(ggml_backend_vk_get_device_count()<1) return 1;
    auto backend = ggml_backend_vk_init(0);
    if (!backend) return 2;
    for (float alpha : {-1.f,0.f,0.8f,1.f}) {
        std::printf("checking alpha=%g\n",alpha);
        auto ctx = ggml_init({16*1024*1024,nullptr,true});
        const int n=2048, hc=4, tokens=7;
        std::vector<float> d(n),x(n*hc*tokens),y(x.size());
        double norm=0;
        for (int j=0;j<n;j++) {d[j]=float(std::cos(j*0.29));norm+=double(d[j])*d[j];}
        for (auto & v : d) v=float(v/std::sqrt(norm));
        for (int j=0;j<int(x.size());j++) x[j]=float(std::sin(j*0.17)+d[j%n]*(j/n-14));
        auto in=ggml_new_tensor_3d(ctx,GGML_TYPE_F32,n,hc,tokens);
        auto dir=ggml_new_tensor_1d(ctx,GGML_TYPE_F32,n);
        auto out=project(ctx,in,dir,alpha);
        auto gf=ggml_new_graph(ctx);
        ggml_set_input(in);ggml_set_input(dir);ggml_set_output(out);
        ggml_build_forward_expand(gf,out);
        auto buf=ggml_backend_alloc_ctx_tensors(ctx,backend);
        if(!buf) return 3;
        ggml_backend_tensor_set(in,x.data(),0,x.size()*sizeof(float));
        if(alpha!=0)ggml_backend_tensor_set(dir,d.data(),0,d.size()*sizeof(float));
        if(alpha!=0.0f && ggml_backend_graph_compute(backend,gf)!=GGML_STATUS_SUCCESS) return 4;
        ggml_backend_tensor_get(out,y.data(),0,y.size()*sizeof(float));
        double worst=0;
        for(int i=0;i<hc*tokens;i++) {
            double dot=0;
            for(int j=0;j<n;j++) dot+=double(x[i*n+j])*d[j];
            for(int j=0;j<n;j++) {
                double want=x[i*n+j]+(alpha<0?1.0:-alpha*dot)*d[j];
                if(!std::isfinite(y[i*n+j])){printf("bad %d %d: %g %g\n",i,j,x[i*n+j],y[i*n+j]);return 5;}
                worst=std::max(worst,std::abs(want-y[i*n+j]));
            }
        }
        std::printf("alpha=%g (-1=add), max abs error %.8g\n",alpha,worst);
        if(worst>1e-4)return 6;
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
    }
    ggml_backend_free(backend);
}
"""
with tempfile.TemporaryDirectory(dir=root.parent) as tmp:
    source = P(tmp)/'test.cpp'
    source.write_text(test,encoding='utf-8')
    exe = P(tmp)/'test.exe'
    subprocess.run(['cl.exe','/nologo','/EHsc','/utf-8','/std:c++17','/I'+str(root/'ggml/include'),str(source),str(lib/'ggml-base.lib'),str(lib/'ggml-vulkan/ggml-vulkan.lib'),'/Fe:'+str(exe)],cwd=tmp,check=True)
    subprocess.run([str(exe)],cwd=build/'bin',check=True)
