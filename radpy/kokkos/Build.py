import os
import sys

def BuildScript():
    """Path of build.sh in the installed package."""
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), "build.sh")

def Main(argv=None):
    """
    Build the Kokkos library into the package.

    Usage: radpy-build [sm80|sm86|sm89|sm90|sm100|sm120] [--wf64]

    Without an architecture, build.sh reads the compute capability of the
    first GPU.  The comment at the top of radpy/kokkos/build.sh gives the
    environment variables.
    """
    argv = sys.argv[1:] if argv is None else list(argv)
    if argv[:1] in (["-h"], ["--help"]):
        print(Main.__doc__.strip())
        return 0
    script = BuildScript()
    if not os.path.isfile(script):
        raise SystemExit(f"radpy-build: the file {script} does not exist.")
    os.execvp("bash", ["bash", script, *argv])

if __name__ == "__main__":
    Main()
