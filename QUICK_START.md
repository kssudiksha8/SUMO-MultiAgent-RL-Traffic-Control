# Quick Start Guide - Running SUMO with Vehicles

## ✅ Fixed Path Issues

All path problems have been resolved. Use one of these methods:

## Method 1: Use Helper Script (Easiest - Recommended)

**From project root:**
```bash
.\run_sumo_gui.bat
```

**Or from Agents directory:**
```bash
cd Agents
.\run_sumo.bat
```

## Method 2: Manual Run (From Agents Directory)

```bash
cd D:\SUMO_PROJECT\Agents
sumo-gui -c double.sumocfg
```

**Important:** You MUST be in the `Agents` directory when running this command!

## Method 3: Use Absolute Path

```bash
sumo-gui -c "D:\SUMO_PROJECT\Agents\double.sumocfg"
```

## Method 4: If SUMO Not in PATH

If you get "command not found", use full path:

```bash
"C:\Program Files (x86)\Eclipse\Sumo\bin\sumo-gui.exe" -c "D:\SUMO_PROJECT\Agents\double.sumocfg"
```

## ✅ What Happens

1. **SUMO GUI Opens** - Shows the double intersection network
2. **No Vehicles Yet** - Network is empty, simulation paused
3. **Click Start Button (▶️)** - Begins simulation
4. **Vehicles Start Flowing** - First vehicle at 1 second
5. **Simulation Runs** - For 60 seconds (1 minute)

## 🔧 Troubleshooting

### Error: "Could not access configuration"

**Solution:** Make sure you're in the correct directory:
```bash
cd D:\SUMO_PROJECT\Agents
sumo-gui -c double.sumocfg
```

### Error: "sumo-gui not found"

**Solution 1:** Add SUMO to PATH
- Add `C:\Program Files (x86)\Eclipse\Sumo\bin` to your PATH

**Solution 2:** Use full path
```bash
"C:\Program Files (x86)\Eclipse\Sumo\bin\sumo-gui.exe" -c "D:\SUMO_PROJECT\Agents\double.sumocfg"
```

**Solution 3:** Use the helper script
```bash
.\run_sumo_gui.bat
```
(It automatically finds SUMO)

## 📋 File Locations

- Config: `D:\SUMO_PROJECT\Agents\double.sumocfg`
- Network: `D:\SUMO_PROJECT\Agents\double.net.xml`
- Routes: `D:\SUMO_PROJECT\Agents\double.rou.xml`

All files are verified and ready!
