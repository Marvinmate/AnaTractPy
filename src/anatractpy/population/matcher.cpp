#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <numeric>
#include <vector>

namespace {
constexpr int points = 24, dims = 72, groups = 13, key_size = groups * 3;

using Key = std::array<float, key_size>;

Key signature(const float* p) {
    Key k{};
    for (int d = 0; d < 3; ++d) {
        k[d] = p[d];
        k[36 + d] = p[69 + d];
    }
    for (int i = 1; i < 12; ++i) {
        for (int d = 0; d < 3; ++d)
            k[i*3+d] = (p[(2*i-1)*3+d] + p[2*i*3+d]) * .5f;
    }
    return k;
}

struct Node {
    Key lo{}, hi{};
    int start, end, axis = -1, child = -1, right = -1;
    float split = 0;
};

struct Tree {
    const float* ref;
    std::vector<Key> keys;
    std::vector<int> order;
    std::vector<Node> nodes;

    Tree(const float* pts, int n) : ref(pts), keys(n), order(n) {
        for (int i = 0; i < n; ++i) keys[i] = signature(pts + i*dims);
        std::iota(order.begin(), order.end(), 0);
        nodes.reserve(n/3);
        build(0,n);
    }

    int build(int first, int last) {
        Node node;
        node.start=first; node.end=last;
        node.lo = keys[order[first]]; node.hi = node.lo;
        for (int i=first+1; i<last; ++i) {
            const Key& p = keys[order[i]];
            for (int d=0; d<key_size; ++d) {
                node.lo[d]=std::min(node.lo[d],p[d]);
                node.hi[d]=std::max(node.hi[d],p[d]);
            }
        }
        const int id = static_cast<int>(nodes.size());
        nodes.push_back(node);
        if (last-first <= 12) return id;
        float widest=-1;
        for (int d=0; d<key_size; ++d) {
            const float width=node.hi[d]-node.lo[d];
            if (width>widest) { widest=width; node.axis=d; }
        }
        const int a=node.axis, mid=(first+last)/2;
        std::nth_element(order.begin()+first,order.begin()+mid,order.begin()+last,
                         [&](int u,int v){return keys[u][a]<keys[v][a];});
        node.split=keys[order[mid]][a];
        node.child=build(first,mid);
        node.right=build(mid,last);
        nodes[id]=node;
        return id;
    }

    static float gap2(const Key& q, const Node& n, int i) {
        const float x=std::max(0.f,std::max(n.lo[i]-q[i],q[i]-n.hi[i]));
        const float y=std::max(0.f,std::max(n.lo[i+1]-q[i+1],q[i+1]-n.hi[i+1]));
        const float z=std::max(0.f,std::max(n.lo[i+2]-q[i+2],q[i+2]-n.hi[i+2]));
        return x*x+y*y+z*z;
    }

    struct Hit { double limit; int id=-1; bool flip=false; };

    static double point2(const float* a,const float* b) {
        const double x=double(a[0])-b[0], y=double(a[1])-b[1], z=double(a[2])-b[2];
        return x*x+y*y+z*z;
    }

    void search(int at, const float* q, const Key& k, double endpoint2, bool flip, Hit& best) const {
        const Node& n=nodes[at];
        const float a=gap2(k,n,0), b=gap2(k,n,36);
        if (a>endpoint2+1e-4f || b>endpoint2+1e-4f) return;
        // Jensen lower bound on disjoint adjacent pairs of arclength samples.
        float lower=std::sqrt(a)+std::sqrt(b);
        for (int i=3; i<36; i+=3) lower+=2*std::sqrt(gap2(k,n,i));
        if (lower>best.limit+0.002f) return;
        if (n.child>=0) {
            const bool left=k[n.axis]<n.split;
            search(left?n.child:n.right,q,k,endpoint2,flip,best);
            search(left?n.right:n.child,q,k,endpoint2,flip,best);
            return;
        }
        for (int j=n.start; j<n.end; ++j) {
            const int id=order[j];
            const float* p=ref+id*dims;
            const double u=point2(q,p), v=point2(q+69,p+69);
            if (u>endpoint2 || v>endpoint2) continue;
            double d=std::sqrt(u)+std::sqrt(v);
            for (int i=3; i<69 && d<=best.limit; i+=3)
                d+=std::sqrt(point2(q+i,p+i));
            if (d<best.limit || (d==best.limit && best.id>=0 && id<best.id))
                best={d,id,flip};
        }
    }
};
} // namespace

extern "C" {
void* make_tree(const float* x, int n) { return new Tree(x,n); }
void destroy_tree(void* p) { delete static_cast<Tree*>(p); }

void nearest64(void* t, const float* query, int n, double radius, double endpoint,
             int* ids, double* mdf, unsigned char* flips) {
    const Tree& tree = *static_cast<const Tree*>(t);
    for (int i=0;i<n;++i) {
        const float* q=query+i*dims;
        Tree::Hit best{radius*points};
        tree.search(0,q,signature(q),endpoint*endpoint,false,best);
        std::array<float,dims> reverse{};
        for (int j=0; j<points; ++j)
            std::copy_n(q+(points-1-j)*3,3,reverse.data()+j*3);
        tree.search(0,reverse.data(),signature(reverse.data()),endpoint*endpoint,true,best);
        ids[i]=best.id;
        mdf[i]=best.id>=0 ? best.limit/points : std::numeric_limits<double>::infinity();
        flips[i]=best.flip;
    }
}

int resample(const float* data, const long long* separators, int n, float* output, float* length) {
    long long start=0;
    std::vector<double> distance;
    for (int i=0;i<n;++i) {
        const long long end=separators[i];
        const float* p=data+3*start;
        const int size=static_cast<int>(end-start);
        if (size<2) return i+1;
        distance.resize(size);
        distance[0]=0;
        for (int j=1;j<size;++j) {
            const double dx=double(p[3*j])-p[3*j-3];
            const double dy=double(p[3*j+1])-p[3*j-2];
            const double dz=double(p[3*j+2])-p[3*j-1];
            distance[j]=distance[j-1]+std::sqrt(dx*dx+dy*dy+dz*dz);
        }
        const double total=distance.back();
        if (!std::isfinite(total) || total<=0) return i+1;
        length[i]=total;
        float* q=output+i*dims;
        std::copy_n(p,3,q);
        std::copy_n(p+3*(size-1),3,q+69);
        int j=1;
        for (int k=1;k<23;++k) {
            const double target=total*k/23.;
            while (distance[j]<target) ++j;
            const double fraction=(target-distance[j-1])/(distance[j]-distance[j-1]);
            for (int d=0;d<3;++d)
                q[3*k+d]=p[3*(j-1)+d]+(double(p[3*j+d])-p[3*(j-1)+d])*fraction;
        }
        start=end+1;
    }
    return 0;
}
}

// Merge per-participant runs sorted by (stratum key, seeded random tie rank).
// The disk-backed input and output arrays share no storage. Geometry never enters the merge.
#include <queue>
extern "C" void merge_runs(const long long* records, const long long* offsets, int subjects,
                           long long* keys, long long* order) {
    struct Cursor { long long at, end; };
    auto later = [records](const Cursor& a, const Cursor& b) {
        const auto *u = records + 3 * a.at, *v = records + 3 * b.at;
        return u[0] != v[0] ? u[0] > v[0] : u[1] > v[1];
    };
    std::priority_queue<Cursor, std::vector<Cursor>, decltype(later)> queue(later);
    for (int i = 0; i < subjects; ++i)
        if (offsets[i] < offsets[i+1]) queue.push({offsets[i], offsets[i+1]});
    for (long long i = 0; !queue.empty(); ++i) {
        auto c = queue.top();
        queue.pop();
        keys[i] = records[3*c.at];
        order[i] = records[3*c.at+2];
        if (++c.at < c.end) queue.push(c);
    }
}
