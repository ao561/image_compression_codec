# This file must import these three names. You are free to move the functions between files, this
# structure is just what we recommend you start with.
from competition.decoder import decode
from competition.encoder import encode, header_bits

if __name__ == "__main__":
    # For convenience only; you can put what you like here, it will not be executed in the
    # competition.
    # Needs the course runner: https://github.com/sigproc-classrooms/sf2_competition_action
    from cued_sf2_lab import competition_runner

    competition_runner.main(__name__, imgs=["lighthouse", "bridge"])
