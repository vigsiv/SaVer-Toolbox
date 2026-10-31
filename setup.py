from setuptools import setup, find_packages

setup(
    name='saverToolbox',
    version='0.1',
    packages=find_packages(include=['saverToolbox', 'saverToolbox.*']),
    python_requires='>=3.10',
    install_requires=[
        'matplotlib',   # For plotting
        'numpy>=2.0',  # For numerical calculations (np.linalg.vector_norm)
        'torch',        # PyTorch
        'cvxpy',       # For optimization
        'torchvision', # For image processing
        'h5py',         # For reading and writing HDF5 files
        'scipy',        # For optimization
        'onnx',         # For the spacecraft docking controller (examples/dockingCWH)
    ],
)