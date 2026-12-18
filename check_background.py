from modules.checks import INPUT, OUT
from summarize import collect
from verify import verify


if __name__ == "__main__":
    source = INPUT / "background"
    output = OUT / "background"
    collect(source, output)
    verify(source, output)
