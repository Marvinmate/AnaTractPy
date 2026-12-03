from setuptools import Extension, setup

# ctypes loads the C ABI directly. Preserve the reference compiler flags and avoid
# Python headers or a PyInit entry point in the scientific engine.
setup(ext_modules=[Extension(
    "streampy.population._matcher",
    sources=["src/streampy/population/matcher.cpp"],
    language="c++",
    extra_compile_args=["-O3", "-std=c++17"],
)])
