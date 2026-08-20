# GitHub Repository Creation and Upload Guide

## Step 1: Create GitHub Repository

1. **Go to GitHub website**: https://github.com
2. **Login** to your account (or create one if needed)
3. **Click the "+"** icon in the top-right corner
4. **Select "New repository"**
5. **Fill in repository details**:
   - Repository name: `g1_preview_control` (or your preferred name)
   - Description: `Bipedal walking controller for Unitree G1 humanoid robot using Preview Control`
   - Public or Private: Choose your preference
   - **DO NOT** initialize with README, .gitignore, or license (we already have them)
6. **Click "Create repository"**

## Step 2: Configure Local Git Repository

### Set your Git credentials (first time only):
```bash
git config --global user.name "Your Name"
git config --global user.email "your.email@example.com"
```

### Rename branch to 'main' (recommended):
```bash
git branch -m main
```

## Step 3: Add Important Files

The `.gitignore` file is already configured to exclude unnecessary files.

### Add the core project files:
```bash
# Add important source files
git add g1_walk.py
git add preview_control.py
git add g1.py
git add CLAUDE.md
git add README.md
git add .gitignore

# Add robot description
git add g1_description/

# Add source directory
git add src/

# Add documentation (optional)
git add GITHUB_GUIDE.md
```

## Step 4: Commit Files

```bash
git commit -m "Initial commit: G1 walking controller with Preview Control

- Implemented Kajita 2003 Preview Control for bipedal walking
- Custom DLS IK solver with null-space optimization
- Multiprocessing architecture for performance
- Genesis Physics simulation integration
- Comprehensive documentation and usage examples"
```

## Step 5: Connect to GitHub and Push

### Add remote repository (replace with your GitHub username):
```bash
git remote add origin https://github.com/YOUR_USERNAME/g1_preview_control.git
```

### Push to GitHub:
```bash
git push -u origin main
```

## Alternative Method: Using GitHub CLI (gh)

If you have GitHub CLI installed (`gh`), you can do it in one command:

```bash
# Create repository and push in one step
gh repo create g1_preview_control --public --source=. --remote=origin --push
```

## Important Files Included

**Core Control Files:**
- `g1_walk.py` - Main walking controller (primary entry point)
- `preview_control.py` - Preview control implementation
- `g1.py` - Simple standing controller
- `src/g1_model_genesis.py` - Robot model wrapper
- `src/inverse_kinematics_genesis.py` - Custom IK solver

**Robot Description:**
- `g1_description/g1_23dof.urdf` - Robot URDF file

**Documentation:**
- `README.md` - Comprehensive documentation
- `CLAUDE.md` - Project instructions for development
- `GITHUB_GUIDE.md` - This guide

## Files Excluded (via .gitignore)

- Log files and CSV data
- Python cache files (`__pycache__/`)
- Backup files (`*_bk.py`, `*.backup`)
- Analysis/debug scripts
- Temporary files
- IDE configuration files

## Post-Upload Steps

1. **Verify repository**: Go to your GitHub repository and check all files are present
2. **Add topics/tags**: Add relevant tags like `robotics`, `bipedal-walking`, `preview-control`, `genesis-physics`
3. **Create releases**: For versioned releases
4. **Add license**: Consider adding a LICENSE file (MIT, Apache 2.0, etc.)

## Useful Git Commands

```bash
# Check status
git status

# View commit history
git log --oneline

# Create branches for development
git checkout -b feature-name

# Merge changes
git merge feature-name

# Pull latest changes
git pull origin main

# Force push (use carefully!)
git push --force origin main
```

## Security Notes

- **Never upload**: API keys, passwords, credentials
- **Check files**: Review `git status` before committing
- **Use .gitignore**: Keep sensitive files excluded
- **Repository visibility**: Choose public/private appropriately