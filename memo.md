to build with GUI:

git clone --recursive https://github.com/isl-org/Open3D.git
cd Open3D
mkdir build && cd build

cmake .. ^
  -G "Visual Studio 17 2022" -A x64 ^
  -DCMAKE_BUILD_TYPE=Release ^
  -DBUILD_GUI=ON ^
  -DENABLE_HEADLESS_RENDERING=OFF ^
  -DBUILD_PYTHON_MODULE=ON ^
  -DBUILD_EXAMPLES=OFF ^
  -DBUILD_UNIT_TESTS=OFF ^
  -DPYTHON_EXECUTABLE=D:\development\Anaconda3\envs\py3.10_tf2.10\python.exe

cmake --build . --config Release -- /m
or 
cmake --build . --config Release --target ALL_BUILD

cmake --build . --config Release --target python-package
cmake --build . --config Release --target pip-package

# Install wheel (adjust path if needed):
python -m pip uninstall open3d
python -m pip install <lib\python_package\pip_package\open3d-*-win_amd64.whl>

test 
python -c "import open3d; print(open3d)"