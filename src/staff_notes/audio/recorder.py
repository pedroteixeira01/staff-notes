import sys

match (sys.platform):
    case "win32":
        print("Windows")
    case "linux":
        print("Linux")
    case "darwin":
        print("MacOS")