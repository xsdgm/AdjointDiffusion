FROM condaforge/miniforge3:latest

ENV DEBIAN_FRONTEND=noninteractive \
    NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility \
    MPLBACKEND=Agg \
    PYTHONUNBUFFERED=1 \
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    MKL_NUM_THREADS=1

RUN printf "numpy==1.26.4\n" > /tmp/constraints.txt \
    && mamba create -y -n adjdiff -c conda-forge \
        python=3.10 \
        "pymeep=*=mpi_mpich_*" \
        "pymeep-extras=*=mpi_mpich_*" \
        "numpy=1.26.4" \
        "scipy>=1.11" \
        "matplotlib-base>=3.8" \
        "pillow>=10.0" \
        "tqdm>=4.66" \
        "nlopt>=2.7.1" \
        "autograd>=1.6" \
        "scikit-image>=0.22" \
        "gdstk>=0.9" \
        pytest \
    && PIP_CONSTRAINT=/tmp/constraints.txt /opt/conda/envs/adjdiff/bin/pip install --no-cache-dir \
        torch==2.0.1+cu117 \
        torchvision==0.15.2+cu117 \
        --index-url https://download.pytorch.org/whl/cu117 \
    && PIP_CONSTRAINT=/tmp/constraints.txt /opt/conda/envs/adjdiff/bin/pip install --no-cache-dir \
        "blobfile==2.1.1" \
    && ln -s /opt/conda/envs/adjdiff /opt/conda/envs/adjoint_diffusion \
    && ln -s /opt/conda/envs/adjdiff /opt/conda/envs/adjoint_diffusion_cpu \
    && /opt/conda/bin/conda init bash \
    && echo "conda activate adjdiff" >> /root/.bashrc \
    && mamba clean -afy \
    && rm -rf /root/.cache /tmp/*

RUN mamba install -y -n adjdiff -c conda-forge "mkl<2026" \
    && /opt/conda/envs/adjdiff/bin/python -c "import meep as mp, meep.adjoint as mpa; print('Meep OK:', mp.__version__)" \
    && mamba clean -afy \
    && rm -rf /root/.cache /tmp/*

ENV CONDA_DEFAULT_ENV=adjdiff \
    CONDA_ENV=adjdiff \
    PYTHONPATH=/workspace \
    PATH=/opt/conda/envs/adjdiff/bin:/opt/conda/bin:$PATH \
    LD_LIBRARY_PATH=/opt/conda/envs/adjdiff/lib

WORKDIR /workspace
CMD ["/bin/bash"]
