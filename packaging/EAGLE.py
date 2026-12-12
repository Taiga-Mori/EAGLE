"""PyInstaller entry point for EAGLE desktop."""
import multiprocessing

if __name__ == '__main__':
    multiprocessing.freeze_support()
    from eaglegaze.desktop import main
    main()
