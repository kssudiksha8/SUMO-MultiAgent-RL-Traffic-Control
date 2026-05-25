# How to Run SUMO with Vehicles

## ✅ Configuration Fixed

The configuration files are now properly set up. The error was likely due to running SUMO from the wrong directory.

## 🚀 Quick Start Methods

### Method 1: Use Helper Script (Recommended)

**Windows Batch File:**
```bash
run_sumo_gui.bat
```

**PowerShell:**
```powershell
.\run_sumo_gui.ps1
```

These scripts automatically:
- Change to the correct directory (Agents/)
- Verify all files exist
- Run SUMO GUI with the correct path

### Method 2: Manual Run (From Agents Directory)

```bash
cd Agents
sumo-gui -c double.sumocfg
```

### Method 3: From Project Root (Using Full Path)

```bash
sumo-gui -c Agents\double.sumocfg
```

**Note:** On Windows, you may need to use backslashes or forward slashes:
```bash
sumo-gui -c Agents/double.sumocfg
```

## 📋 What Happens When You Run

1. **SUMO GUI Opens** - You'll see the double intersection network
2. **No Vehicles Yet** - Network is empty, simulation paused
3. **Click Start Button** - This begins the simulation
4. **Vehicles Start Flowing** - First vehicle appears at 1 second
5. **Continuous Traffic** - Vehicles keep appearing every 15-60 seconds

## 🔧 Troubleshooting

### Error: "Could not access configuration"

**Solution 1:** Run from Agents directory
```bash
cd D:\SUMO_PROJECT\Agents
sumo-gui -c double.sumocfg
```

**Solution 2:** Use absolute path
```bash
sumo-gui -c "D:\SUMO_PROJECT\Agents\double.sumocfg"
```

**Solution 3:** Use the helper script
```bash
.\run_sumo_gui.bat
```

### Error: "File not found"

Check that all files exist:
- `Agents/double.sumocfg` ✓
- `Agents/double.net.xml` ✓
- `Agents/double.rou.xml` ✓

### SUMO Not Found

Ensure SUMO is installed and in your PATH:
```bash
sumo-gui --version
```

If not found, add SUMO to PATH or use full path:
```bash
"C:\Program Files (x86)\Eclipse\Sumo\bin\sumo-gui.exe" -c Agents\double.sumocfg
```

## ✅ Verification

All files are verified and ready:
- ✅ Configuration file: Valid XML
- ✅ Network file: Exists
- ✅ Route file: Valid XML with 28 vehicles + 5 flows
- ✅ Vehicles: Set to start from 1 second (after you click Start)

## 🎯 Next Steps

1. Run one of the methods above
2. Wait for SUMO GUI to open
3. Click the **Start** button (▶️)
4. Watch vehicles flow through intersections!
