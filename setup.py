from setuptools import Extension, setup

# ctypes loads the C ABI directly. Preserve the reference compiler flags and avoid
# Python headers or a PyInit entry point in the scientific engine.
setup(ext_modules=[Extension(
    "anatractpy.population._matcher",
    sources=["src/anatractpy/population/matcher.cpp"],
    language="c++",
    extra_compile_args=["-O3", "-std=c++17"],
)])
