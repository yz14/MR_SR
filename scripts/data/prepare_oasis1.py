"""Prepare only data/raw/oasis1 using the shared public dataset pipeline."""

if __name__ == "__main__":
    if __package__:
        from .prepare_public import main
    else:
        from prepare_public import main

    main(only="oasis1")
