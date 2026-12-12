---
name: DeepSearch AI
colors:
  surface: '#fff8f7'
  surface-dim: '#f0d3d1'
  surface-bright: '#fff8f7'
  surface-container-lowest: '#ffffff'
  surface-container-low: '#fff0ef'
  surface-container: '#ffe9e7'
  surface-container-high: '#ffe2df'
  surface-container-highest: '#f9dcd9'
  on-surface: '#271816'
  on-surface-variant: '#5b403e'
  inverse-surface: '#3e2c2b'
  inverse-on-surface: '#ffedeb'
  outline: '#8f6f6d'
  outline-variant: '#e4beba'
  surface-tint: '#b91a24'
  primary: '#b61722'
  on-primary: '#ffffff'
  primary-container: '#da3437'
  on-primary-container: '#fffbff'
  inverse-primary: '#ffb3ad'
  secondary: '#5d5f5d'
  on-secondary: '#ffffff'
  secondary-container: '#e2e3e0'
  on-secondary-container: '#636563'
  tertiary: '#006765'
  on-tertiary: '#ffffff'
  tertiary-container: '#008280'
  on-tertiary-container: '#f3fffd'
  error: '#ba1a1a'
  on-error: '#ffffff'
  error-container: '#ffdad6'
  on-error-container: '#93000a'
  primary-fixed: '#ffdad7'
  primary-fixed-dim: '#ffb3ad'
  on-primary-fixed: '#410004'
  on-primary-fixed-variant: '#930013'
  secondary-fixed: '#e2e3e0'
  secondary-fixed-dim: '#c6c7c4'
  on-secondary-fixed: '#1a1c1b'
  on-secondary-fixed-variant: '#454745'
  tertiary-fixed: '#87f4f0'
  tertiary-fixed-dim: '#69d8d4'
  on-tertiary-fixed: '#00201f'
  on-tertiary-fixed-variant: '#00504e'
  background: '#fff8f7'
  on-background: '#271816'
  surface-variant: '#f9dcd9'
typography:
  h1:
    fontFamily: Plus Jakarta Sans
    fontSize: 64px
    fontWeight: '800'
    lineHeight: '1.1'
    letterSpacing: -0.02em
  h2:
    fontFamily: Plus Jakarta Sans
    fontSize: 40px
    fontWeight: '700'
    lineHeight: '1.2'
    letterSpacing: -0.01em
  h3:
    fontFamily: Plus Jakarta Sans
    fontSize: 24px
    fontWeight: '700'
    lineHeight: '1.3'
  body-lg:
    fontFamily: Plus Jakarta Sans
    fontSize: 20px
    fontWeight: '400'
    lineHeight: '1.6'
  body-md:
    fontFamily: Plus Jakarta Sans
    fontSize: 16px
    fontWeight: '500'
    lineHeight: '1.5'
  button:
    fontFamily: Plus Jakarta Sans
    fontSize: 16px
    fontWeight: '600'
    lineHeight: '1'
    letterSpacing: 0.01em
rounded:
  sm: 0.25rem
  DEFAULT: 0.5rem
  md: 0.75rem
  lg: 1rem
  xl: 1.5rem
  full: 9999px
spacing:
  section-padding-y: 120px
  container-max-width: 1200px
  grid-gutter: 32px
  card-padding: 40px
---

# Website Design Specification: DeepSearch AI

## 1. Global Styling & Brand Guidelines
* **Design Inspiration:** Appcues.com (specifically the typography, spacing, and alternating colored section blocks).
* **Typography:** Use a soft, modern, and clean Sans-Serif font that matches the Appcues aesthetic (e.g., `Plus Jakarta Sans`). Use heavy font weights (700/800) for headings and readable medium weights (400/500) for body text.
* **Color Palette & Structure:** * The page must use an alternating full-width background color structure for every section, strictly following this pattern: **Off-White -> Red -> Off-White -> Red -> Off-White**.
    * **Off-White (Primary Background):** `#FAFAF7`
    * **Red (Accent/Secondary Background):** `#EF4444` (Ensure text inside red sections is `White` for contrast).
    * **Text (on Off-White):** Dark Charcoal/Slate (`#1E293B`).
* **Corner Styling:** Utilize rounded corners (e.g., `border-radius: 8px` for buttons, `16px` or `24px` / Tailwind `rounded-xl` or `rounded-2xl` for containers) for all cards and media containers to keep it modern and approachable.

---

## 2. Header / Navigation
* **Background:** Off-White (`#FAFAF7`).
* **Layout:** Standard flexbox space-between.
* **Left Side:** "DeepSearch AI" logo/text (Make the "AI" part Red `#EF4444`).
* **Center/Right Side Links:** * Home
    * Features
    * FAQ

---

## 3. Main / Hero Section
* **Background Color:** Off-White (`#FAFAF7`).
* **Layout:** 2-column grid (50/50 split).
* **Left Column (Content):**
    * Large, punchy H1 headline highlighting local, privacy-first AI search.
    * Brief subheadline explaining the value proposition.
    * **Call to Action (CTA):** Two distinct download buttons placed side-by-side. 
        * Button 1: "Download for Mac" (Use an Apple icon).
        * Button 2: "Download for Windows" (Use a Windows icon).
        * *Button Styling:* Solid Red background, white text, 8px rounded corners, hover animation (scale up slightly).
* **Right Column (Visual):**
    * A beautifully framed placeholder for a High-Resolution Video/GIF demonstrating the product UI. Give the video container 16px rounded corners and a soft shadow.

---

## 4. Features Section
* **Background Color:** Red (`#EF4444`).
* **Text Color:** White.
* **Layout:** A centered heading followed by a 3-column grid containing a maximum of 3 Feature Cards.
* **Interactive Hover Cards (Crucial Component):**
    * **Default State:** Clean, translucent glass-morphism cards (white with low opacity) containing 16px rounded corners, the Feature Name (H3), and a short, punchy 10-word description below it.
    * **Hover State:** When the user hovers over a card, trigger a CSS `backdrop-filter: blur(10px)` effect. The card background should reveal/play a looping Video/GIF specific to that feature. The text should remain highly legible over the playing video.

---

## 5. Use Case Section
* **Background Color:** Off-White (`#FAFAF7`).
* **Text Color:** Dark Charcoal.
* **Heading:** Center-aligned, bold H2 text exactly reading: **"Built for non-technical teams with a need for speed"**
* **Layout:** A masonry or alternating zig-zag layout highlighting 2 to 3 use cases (e.g., finding design assets, locating old documents). Pair simple text descriptions with clean UI mockups with 16px rounded corners.

---

## 6. Tech Stack Section
* **Background Color:** Red (`#EF4444`).
* **Text Color:** White.
* **Layout Requirement (The "Box-in-Box" UI):**
    * Create one **Large Outer Container** centered on the page. Give it a distinct border (e.g., semi-transparent white), rounded corners (`rounded-2xl` or 24px), and subtle inner padding.
    * Inside this outer container, arrange **3 Small Cards** horizontally (or stacked on mobile).
    * Each of the 3 small cards must have 16px rounded corners, a solid white (or glass) background, and contain a prominent **SVG icon** representing the tech stack (e.g., CLIP(open ai), FAISS(Meta), RAG(Langchain/Flet)). Include a small label under the SVG.

---

## 7. FAQ & Footer Section
* **Background Color:** Off-White (`#FAFAF7`).
* **Text Color:** Dark Charcoal.
* **FAQ Area:** * Centered heading: "Frequently Asked Questions".
    * Use a modern, clean accordion style for the questions. When expanded, the answer text slides down.
* **Footer Area:**
    * Simple divider line at the top.
    * Copyright text on the left.
    * Links to GitHub, Twitter/X, and Email on the right.