"""Prepare only data/raw/ixi using the shared public dataset pipeline."""

if __name__ == "__main__":
    if __package__:
        from .prepare_public import main
    else:
        from prepare_public import main

    main(only="ixi")
