const { chromium } = require('playwright-extra');
const stealth = require('puppeteer-extra-plugin-stealth')();
const fs = require('fs');
const path = require('path');
const { EventEmitter } = require('events');

chromium.use(stealth);

// ═══════════════════════════════════════════════════════════════
// TASK QUEUE FOR PARALLEL PROCESSING
// ═══════════════════════════════════════════════════════════════
class TaskQueue extends EventEmitter {
  constructor(concurrency = 5) {
    super();
    this.concurrency = concurrency;
    this.running = 0;
    this.queue = [];
    this.results = [];
    this.errors = [];
  }

  async add(task, label = '') {
    return new Promise((resolve, reject) => {
      this.queue.push({ task, label, resolve, reject });
      this.process();
    });
  }

  async process() {
    while (this.running < this.concurrency && this.queue.length > 0) {
      const { task, label, resolve, reject } = this.queue.shift();
      this.running++;
      this.emit('start', { label, pending: this.queue.length, running: this.running });

      try {
        const result = await task();
        this.results.push({ label, result });
        this.emit('complete', { label, result, pending: this.queue.length });
        resolve(result);
      } catch (error) {
        this.errors.push({ label, error });
        this.emit('error', { label, error });
        reject(error);
      } finally {
        this.running--;
        this.process();
      }
    }

    if (this.running === 0 && this.queue.length === 0) {
      this.emit('done', { results: this.results, errors: this.errors });
    }
  }

  async drain() {
    return new Promise(resolve => {
      if (this.running === 0 && this.queue.length === 0) resolve();
      else this.once('done', resolve);
    });
  }
}

// ═══════════════════════════════════════════════════════════════
// MAIN SCRAPER CLASS
// ═══════════════════════════════════════════════════════════════
class NeuroImageScraper {
  constructor(options = {}) {
    this.baseDir = options.baseDir || './scraped_images';
    this.pageConcurrency = options.pageConcurrency || 4;
    this.downloadConcurrency = options.downloadConcurrency || 10;
    this.modelConcurrency = options.modelConcurrency || 3;
    this.browser = null;
    this.context = null;
    this.pagePool = [];
    this.stats = { images: 0, pages: 0, models: 0, pdfs: 0, errors: 0 };
    
    // Master metadata for document generation
    this.masterMetadata = {
      scraped_at: new Date().toISOString(),
      sources: [],
      sections: {}
    };
  }

  async init() {
    fs.mkdirSync(this.baseDir, { recursive: true });

    this.browser = await chromium.launch({
      headless: false,
      args: [
        '--disable-blink-features=AutomationControlled',
        '--window-size=1920,1080',
        '--disable-web-security',
        '--disable-features=IsolateOrigins,site-per-process',
        '--no-sandbox'
      ]
    });

    this.context = await this.browser.newContext({
      userAgent: 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/121.0.0.0 Safari/537.36',
      viewport: { width: 1920, height: 1080 },
      deviceScaleFactor: 2,
      locale: 'en-US',
    });

    for (let i = 0; i < this.pageConcurrency; i++) {
      const page = await this.context.newPage();
      this.pagePool.push({ page, busy: false, id: i });
    }

    console.log(`✓ Initialized with ${this.pageConcurrency} parallel browser tabs\n`);
  }

  async acquirePage() {
    while (true) {
      const available = this.pagePool.find(p => !p.busy);
      if (available) {
        available.busy = true;
        return available;
      }
      await this.delay(100);
    }
  }

  releasePage(pageObj) {
    pageObj.busy = false;
  }

  // ═══════════════════════════════════════════════════════════════
  // NEUROSURGICAL ATLAS
  // ═══════════════════════════════════════════════════════════════
  async scrapeNeurosurgicalAtlas(topics = []) {
    const outDir = path.join(this.baseDir, 'neurosurgicalatlas');
    fs.mkdirSync(outDir, { recursive: true });

    console.log('═══════════════════════════════════════════════════════════');
    console.log('  NEUROSURGICAL ATLAS');
    console.log('═══════════════════════════════════════════════════════════\n');

    const pageObj = await this.acquirePage();
    
    let volumes = [];
    
    if (topics.length > 0) {
      // Search for specific topics
      for (const topic of topics) {
        await pageObj.page.goto(`https://www.neurosurgicalatlas.com/?s=${encodeURIComponent(topic)}`, {
          waitUntil: 'networkidle',
          timeout: 60000
        });
        await this.delay(1500);
        
        const results = await pageObj.page.$$eval('a[href*="/volumes/"]', links =>
          [...new Set(links.map(a => a.href))].filter(h => h.includes('/volumes/'))
        );
        volumes.push(...results);
      }
      volumes = [...new Set(volumes)];
    } else {
      // Get all volumes
      await pageObj.page.goto('https://www.neurosurgicalatlas.com/volumes', {
        waitUntil: 'networkidle',
        timeout: 60000
      });
      await this.humanScroll(pageObj.page);

      volumes = await pageObj.page.$$eval('a[href*="/volumes/"]', links =>
        [...new Set(links.map(a => a.href))]
          .filter(h => h.includes('/volumes/') && !h.endsWith('/volumes/'))
      );
    }
    
    this.releasePage(pageObj);

    console.log(`  Found ${volumes.length} chapters\n`);
    fs.writeFileSync(path.join(outDir, '_index.json'), JSON.stringify(volumes, null, 2));

    const queue = new TaskQueue(this.pageConcurrency);
    const sectionImages = [];

    queue.on('complete', ({ label, result }) => {
      this.stats.pages++;
      if (result?.images) {
        sectionImages.push({
          section: label,
          source: 'neurosurgicalatlas',
          ...result
        });
      }
      console.log(`  ✓ [${this.stats.pages}/${volumes.length}] ${label}`);
    });

    queue.on('error', ({ label, error }) => {
      this.stats.errors++;
      console.error(`  ✗ ${label}: ${error.message}`);
    });

    for (const url of volumes) {
      const slug = url.split('/volumes/')[1]?.replace(/\//g, '_') || 'chapter';
      queue.add(() => this.scrapeAtlasChapter(url, outDir), slug);
    }

    await queue.drain();
    
    // Add to master metadata
    this.masterMetadata.sources.push('neurosurgicalatlas');
    this.masterMetadata.sections['neurosurgicalatlas'] = sectionImages;
    
    console.log(`\n  ✓ Neurosurgical Atlas complete: ${this.stats.pages} chapters\n`);
  }

  async scrapeAtlasChapter(url, baseOutDir) {
    const slug = url.split('/volumes/')[1]?.replace(/\//g, '_') || `chapter_${Date.now()}`;
    const chapterDir = path.join(baseOutDir, slug);
    fs.mkdirSync(chapterDir, { recursive: true });

    const pageObj = await this.acquirePage();
    const page = pageObj.page;

    try {
      const imageUrls = new Set();
      const imageDescriptions = new Map();

      const responseHandler = (res) => {
        const ct = res.headers()['content-type'] || '';
        const resUrl = res.url();
        if ((ct.includes('image') || /\.(jpg|jpeg|png|webp)/i.test(resUrl)) && res.status() === 200) {
          imageUrls.add(resUrl);
        }
      };

      page.on('response', responseHandler);

      await page.goto(url, { waitUntil: 'networkidle', timeout: 45000 });
      await this.humanScroll(page);

      // Extract content and figure captions
      const content = await page.evaluate(() => {
        const title = document.querySelector('h1')?.innerText || '';
        const body = document.querySelector('.entry-content, article')?.innerText || '';
        
        // Get figure captions
        const figures = [...document.querySelectorAll('figure, .wp-block-image')];
        const captions = figures.map(fig => {
          const img = fig.querySelector('img');
          const caption = fig.querySelector('figcaption')?.innerText || img?.alt || '';
          return { src: img?.src, caption };
        });
        
        return { title, body, captions };
      });
      
      fs.writeFileSync(path.join(chapterDir, '_content.txt'), `${content.title}\n\n${content.body}`);
      
      // Map captions to URLs
      content.captions.forEach(c => {
        if (c.src) imageDescriptions.set(c.src, c.caption);
      });

      // Click figures to get high-res
      const figures = await page.$$('figure img, .wp-block-image img, [data-fancybox]');
      for (const fig of figures.slice(0, 30)) {
        await fig.click().catch(() => {});
        await this.delay(400);
        await page.keyboard.press('Escape').catch(() => {});
      }

      page.off('response', responseHandler);
      await page.screenshot({ path: path.join(chapterDir, '_fullpage.png'), fullPage: true });

      // Download images with metadata
      const downloaded = await this.downloadImagesWithCaptions(
        [...imageUrls], 
        imageDescriptions, 
        chapterDir,
        slug
      );

      // Save chapter metadata
      const chapterMeta = {
        url,
        title: content.title,
        section: slug,
        source: 'neurosurgicalatlas',
        images: downloaded
      };
      fs.writeFileSync(path.join(chapterDir, '_metadata.json'), JSON.stringify(chapterMeta, null, 2));

      return chapterMeta;

    } finally {
      this.releasePage(pageObj);
    }
  }

  // ═══════════════════════════════════════════════════════════════
  // RHOTON COLLECTION
  // ═══════════════════════════════════════════════════════════════
  async scrapeRhotonCollection() {
    const outDir = path.join(this.baseDir, 'rhoton_collection');
    fs.mkdirSync(outDir, { recursive: true });

    console.log('═══════════════════════════════════════════════════════════');
    console.log('  RHOTON COLLECTION');
    console.log('═══════════════════════════════════════════════════════════\n');

    const pageObj = await this.acquirePage();
    await pageObj.page.goto('https://www.aans.org/education-publications/references/the-rhoton-collection/', {
      waitUntil: 'networkidle',
      timeout: 60000
    });
    await this.humanScroll(pageObj.page);

    const sectionLinks = await pageObj.page.$$eval('a', links =>
      [...new Set(links.map(a => ({ href: a.href, text: a.innerText })))]
        .filter(l => l.href.includes('aans.org') && (l.href.includes('rhoton') || l.href.includes('anatomy') || l.href.includes('pdf')))
    );
    this.releasePage(pageObj);

    console.log(`  Found ${sectionLinks.length} sections\n`);
    
    const queue = new TaskQueue(this.pageConcurrency);
    const allFiles = [];

    queue.on('complete', ({ label, result }) => {
      if (result?.files) allFiles.push(...result.files);
      console.log(`  ✓ ${label}`);
    });

    for (const link of sectionLinks) {
      queue.add(() => this.scrapeRhotonSection(link.href, outDir, link.text), link.text.slice(0, 40));
    }

    await queue.drain();
    
    // Master metadata
    this.masterMetadata.sources.push('rhoton_collection');
    this.masterMetadata.sections['rhoton_collection'] = allFiles;
    
    fs.writeFileSync(path.join(outDir, '_metadata.json'), JSON.stringify({
      source: 'rhoton_collection',
      files: allFiles
    }, null, 2));

    console.log(`\n  ✓ Rhoton Collection complete: ${allFiles.length} files\n`);
  }

  async scrapeRhotonSection(url, outDir, sectionName) {
    const pageObj = await this.acquirePage();
    const page = pageObj.page;
    const files = [];

    try {
      const responseHandler = async (res) => {
        const ct = res.headers()['content-type'] || '';
        const resUrl = res.url();

        try {
          if (ct.includes('pdf')) {
            const buffer = await res.body();
            const name = path.basename(new URL(resUrl).pathname) || `rhoton_${Date.now()}.pdf`;
            const safeName = name.replace(/[^a-z0-9._-]/gi, '_');
            fs.writeFileSync(path.join(outDir, safeName), buffer);
            files.push({
              filename: safeName,
              url: resUrl,
              type: 'pdf',
              section: sectionName,
              description: `Rhoton Collection: ${sectionName}`
            });
            this.stats.pdfs++;
          } else if (ct.includes('image')) {
            const buffer = await res.body();
            if (buffer.length > 30000) {
              const ext = ct.includes('png') ? 'png' : 'jpg';
              const name = `rhoton_${Date.now()}_${Math.random().toString(36).slice(2, 6)}.${ext}`;
              fs.writeFileSync(path.join(outDir, name), buffer);
              files.push({
                filename: name,
                url: resUrl,
                type: 'image',
                section: sectionName,
                description: `Rhoton anatomy: ${sectionName}`
              });
              this.stats.images++;
            }
          }
        } catch {}
      };

      page.on('response', responseHandler);
      await page.goto(url, { waitUntil: 'networkidle', timeout: 45000 });
      await this.humanScroll(page);

      const dlBtns = await page.$$('a[href*=".pdf"], a[download]');
      for (const btn of dlBtns.slice(0, 10)) {
        await btn.click().catch(() => {});
        await this.delay(500);
      }

      page.off('response', responseHandler);
      return { files };

    } finally {
      this.releasePage(pageObj);
    }
  }

  // ═══════════════════════════════════════════════════════════════
  // SKETCHFAB 3D MODELS
  // ═══════════════════════════════════════════════════════════════
  async scrapeSketchfab(profileOrSearchUrl, maxModels = 50) {
    const isProfile = profileOrSearchUrl.includes('/models');
    const slug = isProfile ? 'sketchfab_atlas' : 'sketchfab_search';
    const outDir = path.join(this.baseDir, slug);
    fs.mkdirSync(outDir, { recursive: true });

    console.log('═══════════════════════════════════════════════════════════');
    console.log(`  SKETCHFAB 3D: ${slug}`);
    console.log('═══════════════════════════════════════════════════════════\n');

    const pageObj = await this.acquirePage();
    await pageObj.page.goto(profileOrSearchUrl, { waitUntil: 'networkidle', timeout: 60000 });
    await this.delay(2000);

    // Scroll to load models
    let prevCount = 0;
    for (let i = 0; i < 20; i++) {
      await pageObj.page.evaluate(() => window.scrollTo(0, document.body.scrollHeight));
      await this.delay(1500);
      const count = await pageObj.page.$$eval('a[href*="/3d-models/"]', els => els.length);
      if (count >= maxModels || count === prevCount) break;
      prevCount = count;
    }

    const modelUrls = await pageObj.page.$$eval('a[href*="/3d-models/"]', links =>
      [...new Set(links.map(a => a.href))].filter(h => h.includes('/3d-models/'))
    );
    this.releasePage(pageObj);

    const targetUrls = modelUrls.slice(0, maxModels);
    console.log(`  Found ${targetUrls.length} models\n`);

    const queue = new TaskQueue(this.modelConcurrency);
    const modelData = [];
    let modelCount = 0;

    queue.on('complete', ({ label, result }) => {
      modelCount++;
      this.stats.models++;
      if (result) modelData.push(result);
      console.log(`  ✓ [${modelCount}/${targetUrls.length}] ${label}`);
    });

    for (const url of targetUrls) {
      const modelName = url.split('/3d-models/')[1]?.split('-').slice(0, 3).join('-') || 'model';
      queue.add(() => this.scrapeSketchfabModel(url, outDir), modelName);
    }

    await queue.drain();
    
    this.masterMetadata.sources.push(slug);
    this.masterMetadata.sections[slug] = modelData;
    
    fs.writeFileSync(path.join(outDir, '_metadata.json'), JSON.stringify({
      source: slug,
      models: modelData
    }, null, 2));

    console.log(`\n  ✓ Sketchfab complete: ${modelCount} models\n`);
  }

  async scrapeSketchfabModel(modelUrl, baseOutDir) {
    const modelId = modelUrl.split('/3d-models/')[1]?.split('-').pop()?.split('?')[0] || Date.now();
    const modelName = modelUrl.split('/3d-models/')[1]?.split('-').slice(0, 4).join('-') || modelId;
    const modelDir = path.join(baseOutDir, `${modelName}_${modelId}`);
    fs.mkdirSync(modelDir, { recursive: true });

    const pageObj = await this.acquirePage();
    const page = pageObj.page;

    try {
      await page.goto(modelUrl, { waitUntil: 'networkidle', timeout: 60000 });
      await this.delay(2500);

      const metadata = await page.evaluate(() => ({
        title: document.querySelector('h1')?.innerText || '',
        description: document.querySelector('[class*="description"]')?.innerText?.slice(0, 500) || '',
        author: document.querySelector('[class*="author"] a, [class*="user"] a')?.innerText || '',
      }));

      const viewer = await page.$('canvas');
      if (!viewer) {
        await page.screenshot({ path: path.join(modelDir, 'page.png') });
        return null;
      }

      await viewer.click();
      await this.delay(800);

      const box = await viewer.boundingBox();
      if (!box) return null;

      const cx = box.x + box.width / 2;
      const cy = box.y + box.height / 2;

      const images = [];

      // 8 rotation angles
      for (let r = 0; r < 8; r++) {
        const filename = `rot_${r.toString().padStart(2, '0')}.png`;
        await viewer.screenshot({ path: path.join(modelDir, filename) });
        images.push({
          filename,
          description: `${metadata.title} - rotation ${r * 45}°`
        });

        await page.mouse.move(cx, cy);
        await page.mouse.down();
        await page.mouse.move(cx + 100, cy, { steps: 5 });
        await page.mouse.up();
        await this.delay(200);
      }

      // Top view
      for (let i = 0; i < 3; i++) {
        await page.mouse.move(cx, cy);
        await page.mouse.down();
        await page.mouse.move(cx, cy - 80, { steps: 5 });
        await page.mouse.up();
        await this.delay(150);
      }
      await viewer.screenshot({ path: path.join(modelDir, 'view_top.png') });
      images.push({ filename: 'view_top.png', description: `${metadata.title} - top view` });

      // Zoomed
      await page.mouse.move(cx, cy);
      for (let z = 0; z < 3; z++) await page.mouse.wheel(0, -150);
      await this.delay(300);
      await viewer.screenshot({ path: path.join(modelDir, 'zoomed.png') });
      images.push({ filename: 'zoomed.png', description: `${metadata.title} - zoomed` });

      const modelMeta = {
        url: modelUrl,
        title: metadata.title,
        description: metadata.description,
        author: metadata.author,
        section: modelName,
        source: 'sketchfab',
        folder: path.basename(modelDir),
        images
      };

      fs.writeFileSync(path.join(modelDir, '_metadata.json'), JSON.stringify(modelMeta, null, 2));

      return modelMeta;

    } finally {
      this.releasePage(pageObj);
    }
  }

  // ═══════════════════════════════════════════════════════════════
  // PUBMED CENTRAL
  // ═══════════════════════════════════════════════════════════════
  async scrapePubMedCentral(topic, maxImages = 50) {
    const slug = topic.replace(/[^a-z0-9]/gi, '_').toLowerCase();
    const outDir = path.join(this.baseDir, `pmc_${slug}`);
    fs.mkdirSync(outDir, { recursive: true });

    console.log('═══════════════════════════════════════════════════════════');
    console.log(`  PUBMED CENTRAL: ${topic}`);
    console.log('═══════════════════════════════════════════════════════════\n');

    const pageObj = await this.acquirePage();
    const page = pageObj.page;
    const imageData = [];

    try {
      const searchQuery = encodeURIComponent(`${topic} neurosurgery anatomy`);
      await page.goto(`https://www.ncbi.nlm.nih.gov/pmc/?term=${searchQuery}`, {
        waitUntil: 'networkidle',
        timeout: 60000
      });
      await this.delay(2000);

      const articleLinks = await page.$$eval('a.docsum-title', links =>
        links.map(a => ({ href: a.href, title: a.innerText })).slice(0, 20)
      );

      console.log(`  Found ${articleLinks.length} articles\n`);

      for (const article of articleLinks) {
        try {
          await page.goto(article.href, { waitUntil: 'networkidle', timeout: 45000 });
          await this.delay(1500);

          const figures = await page.$$eval(
            'figure img, .fig img, a[href*="/figure/"] img',
            (imgs, articleTitle) => imgs.map(img => ({
              src: img.src || img.dataset.src,
              alt: img.alt || '',
              caption: img.closest('figure')?.querySelector('figcaption')?.innerText || '',
              articleTitle
            })).filter(i => i.src),
            article.title
          );

          for (const fig of figures) {
            if (!imageData.find(i => i.url === fig.src)) {
              imageData.push({
                url: fig.src,
                description: fig.caption || fig.alt || `Figure from: ${article.title}`,
                articleTitle: article.title,
                articleUrl: article.href
              });
            }
          }

          console.log(`  ${article.title.slice(0, 50)}...: ${figures.length} figures`);

        } catch (e) {
          console.error(`  Failed: ${article.href}`);
        }

        if (imageData.length >= maxImages) break;
      }

    } finally {
      this.releasePage(pageObj);
    }

    console.log(`\n  Downloading ${imageData.length} images...`);

    const queue = new TaskQueue(this.downloadConcurrency);
    const results = [];

    for (let i = 0; i < imageData.length; i++) {
      const img = imageData[i];
      queue.add(async () => {
        try {
          const response = await this.context.request.get(img.url, { timeout: 20000 });
          const buffer = await response.body();

          if (buffer.length > 10000) {
            const ext = img.url.includes('.png') ? 'png' : 'jpg';
            const filename = `pmc_${slug}_${i.toString().padStart(3, '0')}.${ext}`;
            fs.writeFileSync(path.join(outDir, filename), buffer);

            results.push({
              filename,
              url: img.url,
              description: img.description,
              articleTitle: img.articleTitle,
              section: slug,
              source: 'pmc'
            });
            this.stats.images++;
          }
        } catch {}
      });
    }

    await queue.drain();

    const pmcMeta = {
      topic,
      source: 'pmc',
      section: slug,
      images: results
    };

    fs.writeFileSync(path.join(outDir, '_metadata.json'), JSON.stringify(pmcMeta, null, 2));
    
    // Python format for compatibility
    fs.writeFileSync(path.join(outDir, '_metadata.py'), 
      `# Auto-generated PMC metadata\nIMAGES = ${JSON.stringify({ [slug]: results.map(r => [r.filename, r.url, r.description]) }, null, 4)}`
    );

    this.masterMetadata.sources.push(`pmc_${slug}`);
    this.masterMetadata.sections[`pmc_${slug}`] = results;

    console.log(`\n  ✓ PMC complete: ${results.length} images\n`);
    return results;
  }

  // ═══════════════════════════════════════════════════════════════
  // GOOGLE IMAGES
  // ═══════════════════════════════════════════════════════════════
  async scrapeGoogleImages(query, maxImages = 50) {
    const slug = query.replace(/[^a-z0-9]/gi, '_').toLowerCase();
    const outDir = path.join(this.baseDir, `google_${slug}`);
    fs.mkdirSync(outDir, { recursive: true });

    console.log('═══════════════════════════════════════════════════════════');
    console.log(`  GOOGLE IMAGES: ${query}`);
    console.log('═══════════════════════════════════════════════════════════\n');

    const pageObj = await this.acquirePage();
    const page = pageObj.page;
    const imageUrls = new Set();

    try {
      const searchUrl = `https://www.google.com/search?q=${encodeURIComponent(query)}&tbm=isch&tbs=isz:l`;
      await page.goto(searchUrl, { waitUntil: 'networkidle', timeout: 60000 });
      await this.delay(2000);

      // Accept cookies
      const acceptBtn = await page.$('button:has-text("Accept"), [aria-label*="Accept"]');
      if (acceptBtn) {
        await acceptBtn.click();
        await this.delay(1000);
      }

      // Scroll to load
      let prevCount = 0;
      for (let i = 0; i < 15; i++) {
        await page.evaluate(() => window.scrollTo(0, document.body.scrollHeight));
        await this.delay(1500, 2500);

        const showMore = await page.$('input[value="Show more results"], .mye4qd');
        if (showMore) {
          await showMore.click().catch(() => {});
          await this.delay(2000);
        }

        const currentCount = await page.$$eval('img[data-src], img[src*="encrypted"]', imgs => imgs.length);
        if (currentCount >= maxImages * 2 || currentCount === prevCount) break;
        prevCount = currentCount;
      }

      // Click thumbnails for full-res
      const thumbs = await page.$$('img[data-src], div[data-id] img');
      console.log(`  Extracting from ${Math.min(thumbs.length, maxImages)} thumbnails...\n`);

      for (let i = 0; i < Math.min(thumbs.length, maxImages); i++) {
        try {
          await thumbs[i].click();
          await this.delay(800, 1200);

          const fullResUrl = await page.evaluate(() => {
            const selectors = ['img[data-noaft="1"]', 'img.sFlh5c', 'img.n3VNCb'];
            for (const sel of selectors) {
              const img = document.querySelector(sel);
              if (img?.src?.startsWith('http') && !img.src.includes('google')) {
                return img.src;
              }
            }
            return null;
          });

          if (fullResUrl) imageUrls.add(fullResUrl);
        } catch {}

        if (imageUrls.size >= maxImages) break;
      }

    } finally {
      this.releasePage(pageObj);
    }

    const results = await this.downloadImagesWithMetadata([...imageUrls], outDir, query, 'google', slug);
    console.log(`\n  ✓ Google Images complete: ${results.length} images\n`);
    return results;
  }

  // ═══════════════════════════════════════════════════════════════
  // BING IMAGES
  // ═══════════════════════════════════════════════════════════════
  async scrapeBingImages(query, maxImages = 50) {
    const slug = query.replace(/[^a-z0-9]/gi, '_').toLowerCase();
    const outDir = path.join(this.baseDir, `bing_${slug}`);
    fs.mkdirSync(outDir, { recursive: true });

    console.log('═══════════════════════════════════════════════════════════');
    console.log(`  BING IMAGES: ${query}`);
    console.log('═══════════════════════════════════════════════════════════\n');

    const pageObj = await this.acquirePage();
    const page = pageObj.page;
    const imageUrls = new Set();

    try {
      await page.goto(`https://www.bing.com/images/search?q=${encodeURIComponent(query)}&qft=+filterui:imagesize-large`, {
        waitUntil: 'networkidle',
        timeout: 60000
      });
      await this.delay(2000);

      for (let i = 0; i < 10; i++) {
        await page.evaluate(() => window.scrollTo(0, document.body.scrollHeight));
        await this.delay(1500);
        const count = await page.$$eval('.iusc', els => els.length);
        if (count >= maxImages) break;
      }

      const urls = await page.$$eval('.iusc', els => {
        return els.map(el => {
          try {
            const m = JSON.parse(el.getAttribute('m') || '{}');
            return m.murl || null;
          } catch { return null; }
        }).filter(Boolean);
      });

      urls.slice(0, maxImages).forEach(u => imageUrls.add(u));

    } finally {
      this.releasePage(pageObj);
    }

    const results = await this.downloadImagesWithMetadata([...imageUrls], outDir, query, 'bing', slug);
    console.log(`\n  ✓ Bing Images complete: ${results.length} images\n`);
    return results;
  }

  // ═══════════════════════════════════════════════════════════════
  // DUCKDUCKGO IMAGES
  // ═══════════════════════════════════════════════════════════════
  async scrapeDuckDuckGoImages(query, maxImages = 50) {
    const slug = query.replace(/[^a-z0-9]/gi, '_').toLowerCase();
    const outDir = path.join(this.baseDir, `ddg_${slug}`);
    fs.mkdirSync(outDir, { recursive: true });

    console.log('═══════════════════════════════════════════════════════════');
    console.log(`  DUCKDUCKGO IMAGES: ${query}`);
    console.log('═══════════════════════════════════════════════════════════\n');

    const pageObj = await this.acquirePage();
    const page = pageObj.page;
    const imageUrls = new Set();

    try {
      await page.goto(`https://duckduckgo.com/?q=${encodeURIComponent(query)}&iax=images&ia=images`, {
        waitUntil: 'networkidle',
        timeout: 60000
      });
      await this.delay(2000);

      for (let i = 0; i < 10; i++) {
        await page.evaluate(() => window.scrollTo(0, document.body.scrollHeight));
        await this.delay(1500);
        const count = await page.$$eval('.tile--img__img', imgs => imgs.length);
        if (count >= maxImages) break;
      }

      const thumbs = await page.$$('.tile--img__img');

      for (let i = 0; i < Math.min(thumbs.length, maxImages); i++) {
        try {
          await thumbs[i].click();
          await this.delay(600);

          const fullUrl = await page.evaluate(() => {
            const detail = document.querySelector('.detail__media__img-link, a.detail__media__img-link');
            return detail?.href || null;
          });

          if (fullUrl?.startsWith('http')) imageUrls.add(fullUrl);
        } catch {}
      }

    } finally {
      this.releasePage(pageObj);
    }

    const results = await this.downloadImagesWithMetadata([...imageUrls], outDir, query, 'ddg', slug);
    console.log(`\n  ✓ DuckDuckGo complete: ${results.length} images\n`);
    return results;
  }

  // ═══════════════════════════════════════════════════════════════
  // GENERAL WEBSITE SCRAPER
  // ═══════════════════════════════════════════════════════════════
  async scrapeWebsite(url, options = {}) {
    const {
      minSize = 30000,
      maxImages = 100,
      followLinks = false,
      maxDepth = 1,
      sameDomainOnly = true,
      sectionName = null
    } = options;

    const domain = new URL(url).hostname;
    const slug = sectionName || domain.replace(/\./g, '_');
    const outDir = path.join(this.baseDir, `web_${slug}`);
    fs.mkdirSync(outDir, { recursive: true });

    console.log('═══════════════════════════════════════════════════════════');
    console.log(`  WEBSITE: ${url}`);
    console.log('═══════════════════════════════════════════════════════════\n');

    const visited = new Set();
    const toVisit = [{ url, depth: 0 }];
    const allImageUrls = new Map(); // url -> description

    while (toVisit.length > 0 && allImageUrls.size < maxImages) {
      const { url: currentUrl, depth } = toVisit.shift();

      if (visited.has(currentUrl)) continue;
      visited.add(currentUrl);

      const pageObj = await this.acquirePage();
      const page = pageObj.page;

      try {
        console.log(`  [depth=${depth}] ${currentUrl}`);

        const pageImages = new Map();
        const responseHandler = (res) => {
          const ct = res.headers()['content-type'] || '';
          const resUrl = res.url();
          if (ct.includes('image') || /\.(jpg|jpeg|png|webp|gif)/i.test(resUrl)) {
            pageImages.set(resUrl, '');
          }
        };

        page.on('response', responseHandler);
        await page.goto(currentUrl, { waitUntil: 'networkidle', timeout: 45000 });
        await this.humanScroll(page);
        page.off('response', responseHandler);

        // Get images with alt text
        const domImages = await page.$$eval('img', imgs =>
          imgs.map(i => ({
            src: i.src || i.dataset.src || i.dataset.lazySrc,
            alt: i.alt || i.title || ''
          })).filter(i => i.src?.startsWith('http'))
        );

        domImages.forEach(img => pageImages.set(img.src, img.alt));
        pageImages.forEach((desc, imgUrl) => allImageUrls.set(imgUrl, desc));

        // Follow links
        if (followLinks && depth < maxDepth) {
          const links = await page.$$eval('a[href]', (els, domain, sameDomain) =>
            els.map(a => a.href)
              .filter(h => h.startsWith('http') && (!sameDomain || h.includes(domain)))
          , domain, sameDomainOnly);

          links.slice(0, 20).forEach(link => {
            if (!visited.has(link)) toVisit.push({ url: link, depth: depth + 1 });
          });
        }

      } catch (e) {
        console.error(`    Failed: ${e.message}`);
      } finally {
        this.releasePage(pageObj);
      }

      await this.delay(1000, 2000);
    }

    const results = await this.downloadImagesWithMetadata(
      [...allImageUrls.keys()].slice(0, maxImages),
      outDir,
      slug,
      'web',
      slug,
      minSize,
      allImageUrls
    );

    this.masterMetadata.sources.push(`web_${slug}`);
    this.masterMetadata.sections[`web_${slug}`] = results;

    console.log(`\n  ✓ Website complete: ${results.length} images\n`);
    return results;
  }

  // ═══════════════════════════════════════════════════════════════
  // MULTI-ENGINE SEARCH
  // ═══════════════════════════════════════════════════════════════
  async searchAllEngines(query, maxPerEngine = 30) {
    console.log('\n═══════════════════════════════════════════════════════════');
    console.log(`  MULTI-ENGINE SEARCH: ${query}`);
    console.log('═══════════════════════════════════════════════════════════\n');

    const [google, bing, ddg] = await Promise.all([
      this.scrapeGoogleImages(query, maxPerEngine).catch(() => []),
      this.scrapeBingImages(query, maxPerEngine).catch(() => []),
      this.scrapeDuckDuckGoImages(query, maxPerEngine).catch(() => [])
    ]);

    const total = google.length + bing.length + ddg.length;
    console.log(`\n  ✓ Multi-engine total: ${total} images\n`);
    return { google, bing, ddg, total };
  }

  // ═══════════════════════════════════════════════════════════════
  // DOWNLOAD HELPERS
  // ═══════════════════════════════════════════════════════════════
  async downloadImagesWithCaptions(urls, descriptions, outDir, section) {
    const queue = new TaskQueue(this.downloadConcurrency);
    const results = [];

    for (let i = 0; i < urls.length; i++) {
      const url = urls[i];
      if (!url?.startsWith('http')) continue;

      queue.add(async () => {
        try {
          const response = await this.context.request.get(url, { timeout: 15000 });
          const buffer = await response.body();

          if (buffer.length >= 20000) {
            const ext = url.includes('.png') ? 'png' : 'jpg';
            const filename = `img_${i.toString().padStart(3, '0')}.${ext}`;
            fs.writeFileSync(path.join(outDir, filename), buffer);

            results.push({
              filename,
              url,
              description: descriptions.get(url) || '',
              section
            });
            this.stats.images++;
          }
        } catch {}
      });
    }

    await queue.drain();
    return results;
  }

  async downloadImagesWithMetadata(urls, outDir, topic, source, section, minSize = 20000, descriptionsMap = null) {
    const queue = new TaskQueue(this.downloadConcurrency);
    const results = [];

    for (let i = 0; i < urls.length; i++) {
      const url = urls[i];
      queue.add(async () => {
        try {
          const response = await this.context.request.get(url, {
            timeout: 20000,
            headers: {
              'Accept': 'image/webp,image/apng,image/*,*/*;q=0.8',
              'Referer': new URL(url).origin
            }
          });

          const buffer = await response.body();
          const contentType = response.headers()['content-type'] || '';

          if (buffer.length >= minSize) {
            let ext = 'jpg';
            if (contentType.includes('png') || url.includes('.png')) ext = 'png';
            else if (contentType.includes('webp') || url.includes('.webp')) ext = 'webp';

            const filename = `${source}_${section.slice(0, 20)}_${i.toString().padStart(3, '0')}.${ext}`;
            fs.writeFileSync(path.join(outDir, filename), buffer);

            results.push({
              filename,
              url,
              description: descriptionsMap?.get(url) || `${topic} image`,
              section,
              source,
              size: buffer.length
            });

            this.stats.images++;
          }
        } catch {}
      });
    }

    await queue.drain();

    const metadata = {
      topic,
      source,
      section,
      scraped_at: new Date().toISOString(),
      images: results
    };
    fs.writeFileSync(path.join(outDir, '_metadata.json'), JSON.stringify(metadata, null, 2));

    this.masterMetadata.sources.push(`${source}_${section}`);
    this.masterMetadata.sections[`${source}_${section}`] = results;

    return results;
  }

  // ═══════════════════════════════════════════════════════════════
  // MASTER SCRAPE ALL
  // ═══════════════════════════════════════════════════════════════
  async scrapeAll(options = {}) {
    const {
      atlasTopics = [],
      pmcTopics = [],
      imageSearchQueries = [],
      websites = [],
      skipAtlases = false,
      skipRhoton = false,
      skipSketchfab = false,
      sketchfabMax = 50
    } = options;

    const startTime = Date.now();

    console.log('╔═══════════════════════════════════════════════════════════╗');
    console.log('║     NEURO IMAGE SCRAPER - INTEGRATED PIPELINE             ║');
    console.log('╠═══════════════════════════════════════════════════════════╣');
    console.log(`║  Parallel Pages: ${this.pageConcurrency}                                         ║`);
    console.log(`║  Parallel Downloads: ${this.downloadConcurrency}                                      ║`);
    console.log('╚═══════════════════════════════════════════════════════════╝\n');

    // 1. Educational atlases
    if (!skipAtlases) {
      await this.scrapeNeurosurgicalAtlas(atlasTopics);
    }

    // 2. Rhoton
    if (!skipRhoton) {
      await this.scrapeRhotonCollection();
    }

    // 3. 3D models
    if (!skipSketchfab) {
      await this.scrapeSketchfab('https://sketchfab.com/theneurosurgicalatlas/models', sketchfabMax);
      await this.scrapeSketchfab('https://sketchfab.com/search?q=neurosurgery&type=models', sketchfabMax);
    }

    // 4. PubMed Central
    for (const topic of pmcTopics) {
      await this.scrapePubMedCentral(topic, 30);
    }

    // 5. Image search engines
    for (const query of imageSearchQueries) {
      await this.searchAllEngines(query, 30);
    }

    // 6. Custom websites
    for (const site of websites) {
      const url = typeof site === 'string' ? site : site.url;
      const opts = typeof site === 'string' ? {} : site;
      await this.scrapeWebsite(url, opts);
    }

    // Save master metadata
    this.masterMetadata.completed_at = new Date().toISOString();
    this.masterMetadata.stats = this.stats;
    fs.writeFileSync(
      path.join(this.baseDir, '_master_metadata.json'),
      JSON.stringify(this.masterMetadata, null, 2)
    );

    const elapsed = ((Date.now() - startTime) / 1000 / 60).toFixed(1);

    console.log('╔═══════════════════════════════════════════════════════════╗');
    console.log('║                      SCRAPING COMPLETE                    ║');
    console.log('╠═══════════════════════════════════════════════════════════╣');
    console.log(`║  Pages:    ${this.stats.pages.toString().padEnd(45)}║`);
    console.log(`║  Images:   ${this.stats.images.toString().padEnd(45)}║`);
    console.log(`║  3D Models: ${this.stats.models.toString().padEnd(44)}║`);
    console.log(`║  PDFs:     ${this.stats.pdfs.toString().padEnd(45)}║`);
    console.log(`║  Errors:   ${this.stats.errors.toString().padEnd(45)}║`);
    console.log(`║  Time:     ${(elapsed + ' minutes').padEnd(45)}║`);
    console.log('╚═══════════════════════════════════════════════════════════╝');
    console.log(`\n  Master metadata: ${path.join(this.baseDir, '_master_metadata.json')}\n`);
  }

  // ═══════════════════════════════════════════════════════════════
  // UTILITIES
  // ═══════════════════════════════════════════════════════════════
  async humanScroll(page) {
    const height = await page.evaluate(() => document.body.scrollHeight);
    let pos = 0;
    while (pos < height) {
      pos += Math.random() * 500 + 200;
      await page.evaluate(y => window.scrollTo({ top: y, behavior: 'smooth' }), pos);
      await this.delay(100, 250);
    }
  }

  delay(min, max = min) {
    return new Promise(r => setTimeout(r, max === min ? min : Math.random() * (max - min) + min));
  }

  async close() {
    for (const p of this.pagePool) {
      await p.page.close().catch(() => {});
    }
    await this.browser?.close();
  }
}

module.exports = { NeuroImageScraper, TaskQueue };
