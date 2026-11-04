"""Compatibility preparation entry point; use python -m promptwork prepare."""
def main():
    import sys
    from promptwork.__main__ import main as dispatch
    return dispatch(sys.argv[1:])

if __name__ == '__main__':
    main()
