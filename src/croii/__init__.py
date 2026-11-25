from .cli import main
from .evaluation import word_error_rate

__all__ = ["main", "word_error_rate"]


if __name__ == "__main__":
    main()
