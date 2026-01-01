#!/usr/bin/env node
/**
 * STEP 1: BUILD IMAGE LIBRARY
 * 
 * Pre-scrapes all sources into a local indexed library:
 * - Neurosurgical Atlas (all chapters)
 * - Rhoton Collection
 * - Sketchfab 3D models
 * - PubMed Central figures
 * 
 * Run once, then use library for fast chapter generation.
 * 
 * Usage:
 *   node scripts/01_build_library.js           # Full build
 *   node scripts/01_build_library.js --quick   # Quick test (limited scraping)
 */

const path = require('path');
const fs = require('fs');

// Adjust path to scraper
const scraperPath = path.join(__dirname, '..', 'src', 'scraper', 'scraper.js');

// Check if scraper exists, if not try to copy from uploads
if (!fs.existsSync(scraperPath)) {
  console.log('Scraper not found, checking for uploaded version...');
  
  // Create directory if needed
  const scraperDir = path.dirname(scraperPath);
  fs.mkdirSync(scraperDir, { recursive: true });
  
  // Check common upload locations
  const possiblePaths = [
    '/mnt/user-data/uploads/scraper.js',
    './scraper.js',
    '../scraper.js',
  ];
  
  for (const p of possiblePaths) {
    if (fs.existsSync(p)) {
      fs.copyFileSync(p, scraperPath);
      console.log(`Copied scraper from ${p}`);
      break;
    }
  }
}

// Try to load scraper
let NeuroImageScraper;
try {
  ({ NeuroImageScraper } = require(scraperPath));
} catch (e) {
  console.error('Could not load scraper. Please ensure scraper.js is in src/scraper/');
  console.error('Error:', e.message);
  process.exit(1);
}

// ═══════════════════════════════════════════════════════════════
// CONFIGURATION
// ═══════════════════════════════════════════════════════════════

const CONFIG = {
  // Output directory
  libraryDir: './image_library',
  
  // Scraper settings
  pageConcurrency: 4,
  downloadConcurrency: 10,
  modelConcurrency: 3,
  
  // Full scrape options
  fullScrape: {
    // All atlas chapters
    atlasTopics: [],  // Empty = all
    
    // PMC topics for comprehensive coverage
    pmcTopics: [
      'pterional craniotomy anatomy',
      'anterior clinoidectomy surgical',
      'sylvian fissure dissection',
      'circle of willis anatomy',
      'transsphenoidal approach',
      'cerebral aneurysm microsurgery',
      'skull base surgical anatomy',
      'cavernous sinus anatomy',
      'posterior fossa approach',
      'cervical spine anterior approach',
      'lumbar microdiscectomy',
      'brain arteriovenous malformation',
      'cranial nerves surgical anatomy',
      'ventricular system anatomy',
    ],
    
    // Skip options
    skipAtlases: false,
    skipRhoton: false,
    skipSketchfab: false,
    sketchfabMax: 100,
  },
  
  // Quick scrape options (for testing)
  quickScrape: {
    atlasTopics: ['pterional craniotomy'],
    pmcTopics: ['circle of willis anatomy'],
    skipAtlases: false,
    skipRhoton: true,
    skipSketchfab: true,
    sketchfabMax: 10,
  },
};

// ═══════════════════════════════════════════════════════════════
// MAIN
// ═══════════════════════════════════════════════════════════════

async function main() {
  const args = process.argv.slice(2);
  const quickMode = args.includes('--quick');
  const scrapeConfig = quickMode ? CONFIG.quickScrape : CONFIG.fullScrape;
  
  console.log('╔═══════════════════════════════════════════════════════════╗');
  console.log('║                                                           ║');
  console.log('║     STEP 1: BUILD IMAGE LIBRARY                           ║');
  console.log('║                                                           ║');
  console.log(`║     Mode: ${quickMode ? 'QUICK (testing)' : 'FULL (comprehensive)'}                            ║`);
  console.log('║                                                           ║');
  console.log('╚═══════════════════════════════════════════════════════════╝');
  console.log();
  
  // Create library directory
  fs.mkdirSync(CONFIG.libraryDir, { recursive: true });
  
  // Create subdirectories for organization
  const subDirs = ['atlas', 'rhoton', 'sketchfab', 'pmc'];
  for (const dir of subDirs) {
    fs.mkdirSync(path.join(CONFIG.libraryDir, dir), { recursive: true });
  }
  
  const startTime = Date.now();
  
  try {
    const scraper = new NeuroImageScraper({
      baseDir: CONFIG.libraryDir,
      pageConcurrency: CONFIG.pageConcurrency,
      downloadConcurrency: CONFIG.downloadConcurrency,
      modelConcurrency: CONFIG.modelConcurrency,
    });
    
    await scraper.init();
    
    // Run comprehensive scrape
    await scraper.scrapeAll(scrapeConfig);
    
    await scraper.close();
    
    const elapsed = ((Date.now() - startTime) / 1000 / 60).toFixed(1);
    
    // Save library manifest
    const manifest = {
      built_at: new Date().toISOString(),
      mode: quickMode ? 'quick' : 'full',
      config: scrapeConfig,
      stats: scraper.stats,
      elapsed_minutes: parseFloat(elapsed),
    };
    
    fs.writeFileSync(
      path.join(CONFIG.libraryDir, 'manifest.json'),
      JSON.stringify(manifest, null, 2)
    );
    
    console.log();
    console.log('╔═══════════════════════════════════════════════════════════╗');
    console.log('║                   LIBRARY BUILD COMPLETE                  ║');
    console.log('╠═══════════════════════════════════════════════════════════╣');
    console.log(`║  Images:   ${scraper.stats.images.toString().padEnd(45)}║`);
    console.log(`║  3D Models: ${scraper.stats.models.toString().padEnd(44)}║`);
    console.log(`║  PDFs:     ${scraper.stats.pdfs.toString().padEnd(45)}║`);
    console.log(`║  Time:     ${(elapsed + ' minutes').padEnd(45)}║`);
    console.log('╠═══════════════════════════════════════════════════════════╣');
    console.log('║  Next step:                                               ║');
    console.log('║    python scripts/02_index_library.py                     ║');
    console.log('╚═══════════════════════════════════════════════════════════╝');
    
  } catch (error) {
    console.error('\nLibrary build failed:', error);
    process.exit(1);
  }
}

main().catch(console.error);
