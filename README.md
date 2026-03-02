## Building and Running

### Build

1. **Set up the build directory** (first time):

```bash
meson setup build
```
2. **Reconfigure the build**  (after code or option changes):

```bash
meson setup --reconfigure build
```

3. **Compile the project**:

```bash
meson compile -C build
```
### RUN

**Run the executable**:

```bash
./build/CTSVolumeReconstruction
```

