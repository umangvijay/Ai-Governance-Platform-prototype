# GitHub Pages Deployment Guide

**Author:** Umang Vijay  
**GitHub:** https://github.com/umangvijay/Ai-Governance-Platform

---

## 🌐 Create Working Website Link

### Step 1: Push Code to GitHub

```bash
# Initialize git (if not already done)
cd "d:\c++ homework\python\ml projects\ai_governance_platform"
git init

# Add all files
git add .

# Commit
git commit -m "Initial commit - AI Governance Platform"

# Add remote (replace with your repository)
git remote add origin https://github.com/umangvijay/Ai-Governance-Platform.git

# Push to GitHub
git push -u origin main
```

### Step 2: Enable GitHub Pages

1. Go to your repository: https://github.com/umangvijay/Ai-Governance-Platform
2. Click **Settings** (top right)
3. Scroll down to **Pages** (left sidebar)
4. Under **Source**, select:
   - Branch: `gh-pages`
   - Folder: `/ (root)`
5. Click **Save**

### Step 3: Deploy Frontend

```bash
# Navigate to frontend
cd frontend

# Install dependencies
npm install

# Build the app
npm run build

# Deploy to GitHub Pages
npm run deploy
```

This will:
- Build the React app
- Create a `gh-pages` branch
- Push the build to GitHub Pages
- Your site will be live at: **https://umangvijay.github.io/Ai-Governance-Platform**

---

## 🚀 Automated Deployment (CI/CD)

The `.github/workflows/ci-cd.yml` file automatically deploys on every push to `main`:

```yaml
# Automatic deployment happens when you push:
git add .
git commit -m "Update dashboard"
git push origin main

# GitHub Actions will:
# 1. Run tests
# 2. Build frontend
# 3. Deploy to GitHub Pages
# 4. Deploy API to Cloud Run
```

---

## 📋 Your Live Links

After deployment, your platform will be available at:

### 🌐 **Main Website (GitHub Pages)**
```
https://umangvijay.github.io/Ai-Governance-Platform
```

### 📊 **Dashboard Features**
- Interactive heatmaps
- Forecast visualizations
- AI Copilot chat interface
- SHAP explainability
- Resource optimization views

### ⚙️ **API Endpoints (if deployed to Cloud Run)**
```
https://ai-governance-api-[YOUR-PROJECT-ID].run.app
```

### 📚 **Documentation**
```
https://umangvijay.github.io/Ai-Governance-Platform/docs
```

---

## 🔧 Custom Domain (Optional)

To use a custom domain like `ai-governance.umangvijay.dev`:

1. Create a file `frontend/public/CNAME` with your domain:
   ```
   ai-governance.umangvijay.dev
   ```

2. In your domain provider (e.g., Cloudflare, GoDaddy):
   - Add a CNAME record pointing to: `umangvijay.github.io`

3. Redeploy:
   ```bash
   npm run deploy
   ```

---

## 📱 What Your Website Will Show

### Homepage
- Platform overview
- Key metrics dashboard
- Live demo access

### Dashboard
- **District Heatmap**: Interactive map showing complaint distribution
- **Forecast Trends**: 7-30 day predictions by category
- **Optimization View**: Top 5 areas needing resources
- **AI Copilot**: Chat interface for natural language queries
- **Explainability**: SHAP visualizations for decisions

### Features
- Real-time data updates
- Responsive design (mobile-friendly)
- Dark/light mode toggle
- Export reports as PDF
- Multi-language support

---

## 🎨 Customization

### Change Colors
Edit `frontend/src/Dashboard.css`:
```css
/* Change primary gradient */
background: linear-gradient(135deg, #YOUR_COLOR1 0%, #YOUR_COLOR2 100%);
```

### Add Your Logo
Replace `frontend/public/logo.png` with your logo

### Update Content
Edit `frontend/src/Dashboard.jsx` to customize:
- KPI metrics
- Chart data
- Text content

---

## 🔍 Verify Deployment

After deploying, check:

1. **GitHub Pages Status**
   - Go to Settings > Pages
   - Should show: "Your site is published at..."

2. **Build Status**
   - Go to Actions tab
   - Check if workflow succeeded

3. **Live Site**
   - Visit: https://umangvijay.github.io/Ai-Governance-Platform
   - Should load within 30 seconds

---

## 🐛 Troubleshooting

### Issue: 404 Page Not Found
**Solution:**
```bash
# Ensure gh-pages branch exists
git branch -a

# If missing, deploy again
cd frontend
npm run deploy
```

### Issue: Build Fails
**Solution:**
```bash
# Clear cache and rebuild
cd frontend
rm -rf node_modules build
npm install
npm run build
```

### Issue: Changes Not Showing
**Solution:**
```bash
# Clear GitHub Pages cache
# Wait 5-10 minutes
# Hard refresh browser (Ctrl+Shift+R)
```

---

## 📊 Analytics (Optional)

Add Google Analytics to track visitors:

1. Get tracking ID from Google Analytics
2. Add to `frontend/public/index.html`:
```html
<script async src="https://www.googletagmanager.com/gtag/js?id=YOUR-ID"></script>
```

---

## ✅ Checklist

- [ ] Code pushed to GitHub
- [ ] GitHub Pages enabled
- [ ] Frontend deployed (`npm run deploy`)
- [ ] Website accessible at GitHub Pages URL
- [ ] Dashboard loads correctly
- [ ] All features working
- [ ] Mobile responsive
- [ ] Custom domain configured (optional)

---

## 🎉 Success!

Your AI Governance Platform is now live at:

**https://umangvijay.github.io/Ai-Governance-Platform**

Share this link for:
- Hackathon submissions
- Portfolio showcase
- Government demonstrations
- Investor presentations

---

## 📞 Support

- **Author:** Umang Vijay
- **Email:** example@gmail.com
- **GitHub:** https://github.com/umangvijay/Ai-Governance-Platform
- **Issues:** https://github.com/umangvijay/Ai-Governance-Platform/issues

---

**Happy Deploying! 🚀**
