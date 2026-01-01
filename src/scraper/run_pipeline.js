#!/usr/bin/env node
/**
 * NEURO IMAGE PIPELINE - MAIN RUNNER
 * 
 * Complete pipeline:
 *   Stage 0: Automated image scraping (Node.js/Playwright)
 *   Stage 1: Metadata aggregation (Python)
 *   Stage 2: Document generation (Python)
 * 
 * Usage:
 *   node run_pipeline.js                    # Run full pipeline
 *   node run_pipeline.js --scrape-only      # Only scrape
 *   node run_pipeline.js --doc-only         # Only generate doc (uses existing scraped data)
 */

const { NeuroImageScraper } = require('./scraper.js');
const { execSync, spawn } = require('child_process');
const path = require('path');
const fs = require('fs');

// ═══════════════════════════════════════════════════════════════
// CONFIGURATION
// ═══════════════════════════════════════════════════════════════
const CONFIG = {
  // Output directories
  scrapedDir: './scraped_images',
  documentInputDir: './document_input',
  outputDocx: './Neurosurgical_Reference.docx',

  // Scraper settings
  pageConcurrency: 4,
  downloadConcurrency: 10,
  modelConcurrency: 3,

  // What to scrape
  scrapeOptions: {
    // Specific atlas topics (leave empty for all)
    atlasTopics: [
      // 'cerebral aneurysm',
      // 'skull base surgery',
    ],

    // PubMed Central search topics
    pmcTopics: [
      'circle of willis anatomy',
      'transsphenoidal approach',
      'cerebral aneurysm microsurgery',
      'skull base surgical anatomy',
    ],

    // Multi-engine image search queries
    imageSearchQueries: [
      'neurosurgical anatomy cerebral cortex labeled',
      'skull base surgical approaches diagram',
      'brain arteriovenous malformation anatomy',
      'cranial nerves surgical anatomy',
    ],

    // Custom websites to scrape
    websites: [
      'https://radiopaedia.org/articles/circle-of-willis',
      {
        url: 'https://www.kenhub.com/en/library/anatomy/the-brain',
        followLinks: false,
        maxImages: 20
      }
    ],

    // Skip options
    skipAtlases: false,
    skipRhoton: false,
    skipSketchfab: false,
    sketchfabMax: 30
  }
};

// ═══════════════════════════════════════════════════════════════
// PIPELINE STAGES
// ═══════════════════════════════════════════════════════════════

async function runStage0_Scraping() {
  console.log('\n');
  console.log('╔═══════════════════════════════════════════════════════════╗');
  console.log('║  STAGE 0: AUTOMATED IMAGE SCRAPING                        ║');
  console.log('╚═══════════════════════════════════════════════════════════╝\n');

  const scraper = new NeuroImageScraper({
    baseDir: CONFIG.scrapedDir,
    pageConcurrency: CONFIG.pageConcurrency,
    downloadConcurrency: CONFIG.downloadConcurrency,
    modelConcurrency: CONFIG.modelConcurrency
  });

  await scraper.init();
  await scraper.scrapeAll(CONFIG.scrapeOptions);
  await scraper.close();

  return true;
}

function runStage1_Aggregation() {
  console.log('\n');
  console.log('╔═══════════════════════════════════════════════════════════╗');
  console.log('║  STAGE 1: METADATA AGGREGATION                            ║');
  console.log('╚═══════════════════════════════════════════════════════════╝\n');

  try {
    execSync(
      `python3 aggregate_metadata.py --input "${CONFIG.scrapedDir}" --output "${CONFIG.documentInputDir}"`,
      { stdio: 'inherit', cwd: __dirname }
    );
    return true;
  } catch (error) {
    console.error('Stage 1 failed:', error.message);
    return false;
  }
}

function runStage2_DocumentGeneration() {
  console.log('\n');
  console.log('╔═══════════════════════════════════════════════════════════╗');
  console.log('║  STAGE 2: DOCUMENT GENERATION                             ║');
  console.log('╚═══════════════════════════════════════════════════════════╝\n');

  try {
    const structurePath = path.join(CONFIG.documentInputDir, 'document_structure.json');
    execSync(
      `python3 create_document.py --input "${structurePath}" --output "${CONFIG.outputDocx}"`,
      { stdio: 'inherit', cwd: __dirname }
    );
    return true;
  } catch (error) {
    console.error('Stage 2 failed:', error.message);
    return false;
  }
}

// ═══════════════════════════════════════════════════════════════
// MAIN
// ═══════════════════════════════════════════════════════════════

async function main() {
  const args = process.argv.slice(2);
  const scrapeOnly = args.includes('--scrape-only');
  const docOnly = args.includes('--doc-only');
  const aggregateOnly = args.includes('--aggregate-only');

  console.log('╔═══════════════════════════════════════════════════════════╗');
  console.log('║                                                           ║');
  console.log('║     NEURO IMAGE PIPELINE                                  ║');
  console.log('║     Automated Medical Image Collection & Documentation    ║');
  console.log('║                                                           ║');
  console.log('╚═══════════════════════════════════════════════════════════╝');

  const startTime = Date.now();

  try {
    // Stage 0: Scraping
    if (!docOnly && !aggregateOnly) {
      await runStage0_Scraping();
    }

    // Stage 1: Aggregation
    if (!scrapeOnly) {
      runStage1_Aggregation();
    }

    // Stage 2: Document Generation
    if (!scrapeOnly && !aggregateOnly) {
      runStage2_DocumentGeneration();
    }

    const elapsed = ((Date.now() - startTime) / 1000 / 60).toFixed(1);

    console.log('\n');
    console.log('╔═══════════════════════════════════════════════════════════╗');
    console.log('║                   PIPELINE COMPLETE                       ║');
    console.log('╠═══════════════════════════════════════════════════════════╣');
    console.log(`║  Total time: ${elapsed} minutes`.padEnd(60) + '║');
    console.log(`║  Output: ${CONFIG.outputDocx}`.padEnd(60) + '║');
    console.log('╚═══════════════════════════════════════════════════════════╝');

  } catch (error) {
    console.error('\n\nPipeline failed:', error);
    process.exit(1);
  }
}

// Check for Python dependencies
function checkPythonDeps() {
  try {
    execSync('python3 -c "import docx"', { stdio: 'ignore' });
  } catch {
    console.log('\n⚠ Installing Python dependencies...');
    execSync('pip3 install python-docx', { stdio: 'inherit' });
  }
}

checkPythonDeps();
main().catch(console.error);
