#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>

// The phase-5 Python algorithm, in voxel-corner coordinates. Do not
// enable fast-math or FMA: keep the original double-precision operations.
struct Buffer {
    Py_buffer v{};
    ~Buffer() { if (v.obj) PyBuffer_Release(&v); }
};
using Index = Py_ssize_t;
static void add_voxel(const double* p, const Index* shape,
                      std::vector<Index>& ids) {
    Index q[3];
    for (int k=0;k<3;++k) {
        if (!std::isfinite(p[k])) throw std::domain_error("Nonfinite voxel coordinates");
        if (!(p[k]>=0.0 && p[k]<static_cast<double>(shape[k]))) return;
        q[k]=static_cast<Index>(std::floor(p[k]));
    }
    ids.push_back((q[0]*shape[1]+q[1])*shape[2]+q[2]);
}
static void segment(const double* a, const double* b, const Index* shape,
                    std::vector<double>& cuts, std::vector<Index>& ids) {
    double d[3]={b[0]-a[0],b[1]-a[1],b[2]-a[2]};
    if (d[0]==0.0 && d[1]==0.0 && d[2]==0.0) return;
    double lo=0.0, hi=1.0;
    for(int k=0;k<3;++k) {
        if (!std::isfinite(d[k])) throw std::domain_error("Nonfinite segment delta");
        if(d[k]==0.0) {
            if(!(a[k]>=0.0 && a[k]<static_cast<double>(shape[k]))) return;
            continue;
        }
        double t0=-a[k]/d[k], t1=(static_cast<double>(shape[k])-a[k])/d[k];
        if(t1<t0) std::swap(t0,t1);
        lo=std::max(lo,t0); hi=std::min(hi,t1);
        if(hi<=lo) return;
    }
    cuts.clear(); cuts.push_back(lo); cuts.push_back(hi);
    for(int k=0;k<3;++k) {
        if(d[k]==0.0) continue;
        double e0=a[k]+lo*d[k], e1=a[k]+hi*d[k];
        if(e1<e0) std::swap(e0,e1);
        // Clamp before casting to avoid conversion overflow for extreme input.
        double start=std::max(1.0,std::floor(e0)+1.0);
        double stop=std::min(static_cast<double>(shape[k]),std::ceil(e1));
        if(!(start<stop)) continue;
        for(Index j=static_cast<Index>(start);j<static_cast<Index>(stop);++j) {
            double t=(static_cast<double>(j)-a[k])/d[k];
            if(t>lo && t<hi) cuts.push_back(t);
        }
    }
    std::sort(cuts.begin(),cuts.end());
    cuts.erase(std::unique(cuts.begin(),cuts.end()),cuts.end());
    for(size_t j=1;j<cuts.size();++j) {
        const double mid=cuts[j-1]+(cuts[j]-cuts[j-1])/2.0;
        const double p[3]={a[0]+mid*d[0],a[1]+mid*d[1],a[2]+mid*d[2]};
        add_voxel(p,shape,ids);
    }
}
static PyObject* accumulate(PyObject*,PyObject* args) {
    PyObject *points,*data;
    if(!PyArg_ParseTuple(args,"OO",&points,&data)) return nullptr;
    Buffer p,c;
    if(PyObject_GetBuffer(points,&p.v,PyBUF_C_CONTIGUOUS|PyBUF_FORMAT)<0) return nullptr;
    if(PyObject_GetBuffer(data,&c.v,PyBUF_C_CONTIGUOUS|PyBUF_FORMAT|PyBUF_WRITABLE)<0) return nullptr;
    const bool signed64=c.v.format && (std::strcmp(c.v.format,"l")==0 || std::strcmp(c.v.format,"q")==0);
    if(p.v.ndim!=2 || p.v.shape[1]!=3 || p.v.itemsize!=8 || !p.v.format || std::strcmp(p.v.format,"d")!=0 || c.v.ndim!=3 || c.v.itemsize!=8 || !signed64 || p.v.shape[0]<2 || c.v.shape[0]<1 || c.v.shape[1]<1 || c.v.shape[2]<1) {
        PyErr_SetString(PyExc_ValueError,"Expected contiguous float64 XYZ and writable int64 3D counts"); return nullptr;
    }
    try {
        const Index n=p.v.shape[0]; const Index* shape=c.v.shape;
        const char* raw=static_cast<const char*>(p.v.buf);
        std::vector<Index> ids; std::vector<double> cuts;
        ids.reserve(static_cast<size_t>(n)); cuts.reserve(16);
        double a[3],b[3];
        std::memcpy(a,raw,24);
        for(int k=0;k<3;++k) if(!std::isfinite(a[k])) throw std::domain_error("Nonfinite voxel coordinates");
        add_voxel(a,shape,ids);
        for(Index i=1;i<n;++i) {
            std::memcpy(b,raw+i*24,24);
            for(int k=0;k<3;++k) if(!std::isfinite(b[k])) throw std::domain_error("Nonfinite voxel coordinates");
            add_voxel(b,shape,ids);
            segment(a,b,shape,cuts,ids);
            std::copy(b,b+3,a);
        }
        std::sort(ids.begin(),ids.end()); ids.erase(std::unique(ids.begin(),ids.end()),ids.end());
        char* dst=static_cast<char*>(c.v.buf);
        for(Index i:ids) {
            int64_t value; std::memcpy(&value,dst+i*8,8);
            if(value==std::numeric_limits<int64_t>::max()) throw std::overflow_error("Voxel count exceeds int64 range");
        }
        for(Index i:ids) {
            int64_t value; std::memcpy(&value,dst+i*8,8); ++value; std::memcpy(dst+i*8,&value,8);
        }
        return PyLong_FromSize_t(ids.size());
    } catch(const std::bad_alloc&) { return PyErr_NoMemory(); }
      catch(const std::exception& e) { PyErr_SetString(PyExc_ValueError,e.what()); return nullptr; }
}

// Same half-open voxel and positive-length segment conventions as accumulate.
// The caller tests stored vertices separately, as in the original extract.
static PyObject* intersects(PyObject*, PyObject* args) {
    PyObject *points, *mask;
    if(!PyArg_ParseTuple(args,"OO",&points,&mask)) return nullptr;
    Buffer p,m;
    if(PyObject_GetBuffer(points,&p.v,PyBUF_C_CONTIGUOUS|PyBUF_FORMAT)<0) return nullptr;
    if(PyObject_GetBuffer(mask,&m.v,PyBUF_C_CONTIGUOUS|PyBUF_FORMAT)<0) return nullptr;
    if(p.v.ndim!=2 || p.v.shape[1]!=3 || p.v.shape[0]<2 ||
       p.v.itemsize!=8 || !p.v.format || std::strcmp(p.v.format,"d")!=0 ||
       m.v.ndim!=3 || m.v.itemsize!=1 || !m.v.format || std::strcmp(m.v.format,"?")!=0 ||
       m.v.shape[0]<1 || m.v.shape[1]<1 || m.v.shape[2]<1) {
        PyErr_SetString(PyExc_ValueError,"Expected contiguous float64 XYZ and 3D boolean mask");
        return nullptr;
    }
    try {
        const Index n=p.v.shape[0]; const Index* shape=m.v.shape;
        const char* raw=static_cast<const char*>(p.v.buf);
        const unsigned char* support=static_cast<const unsigned char*>(m.v.buf);
        std::vector<Index> ids; std::vector<double> cuts;
        ids.reserve(32); cuts.reserve(16);
        double a[3],b[3]; std::memcpy(a,raw,24);
        for(int k=0;k<3;++k) if(!std::isfinite(a[k])) throw std::domain_error("Nonfinite voxel coordinates");
        for(Index i=1;i<n;++i) {
            std::memcpy(b,raw+i*24,24);
            for(int k=0;k<3;++k) if(!std::isfinite(b[k])) throw std::domain_error("Nonfinite voxel coordinates");
            ids.clear(); segment(a,b,shape,cuts,ids);
            for(Index j:ids) if(support[j]) Py_RETURN_TRUE;
            std::copy(b,b+3,a);
        }
        Py_RETURN_FALSE;
    } catch(const std::bad_alloc&) { return PyErr_NoMemory(); }
      catch(const std::exception& e) { PyErr_SetString(PyExc_ValueError,e.what()); return nullptr; }
}

static PyMethodDef methods[]={{"accumulate",accumulate,METH_VARARGS,"Accumulate one validated polyline, once per visited voxel."},{"intersects",intersects,METH_VARARGS,"Test segment crossings against a boolean mask."},{nullptr,nullptr,0,nullptr}};
static PyModuleDef module={PyModuleDef_HEAD_INIT,"_density",nullptr,-1,methods};
PyMODINIT_FUNC PyInit__density(void){ return PyModule_Create(&module); }
