#!/usr/bin/env python3
"""
Stealth Web Image Downloader v2.0
Production-ready async image scraper with JS rendering, deduplication, and resume capability.

Part of: unified_pipeline_complete
Module: image_scraper
"""

import asyncio
import argparse
import hashlib
import json
import logging
import os
import re
import sys
import tempfile
from io import BytesIO
from typing import Dict, Optional, Set, Tuple
from urllib.parse import urljoin, urlparse, unquote
from urllib.robotparser import RobotFileParser

import aiohttp
from PIL import Image
from tqdm.asyncio import tqdm
from playwright.async_api import async_playwright, Page

# --- CONFIGURATION ---
MODERN_UAS = [
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36",
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36",
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36",
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64; rv:123.0) Gecko/20100101 Firefox/123.0",
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 14_3_1) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/17.2 Safari/605.1.15",
]

IMAGE_EXTENSIONS = {'jpg', 'jpeg', 'png', 'gif', 'webp', 'bmp', 'svg', 'ico', 'tiff', 'avif'}

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S"
)
logger = logging.getLogger("ImageScraper")


class AsyncDownloader:
    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.output_dir = os.path.abspath(args.output)
        self.min_size = self._parse_size(args.min_size)
        self.max_size = self._parse_size(args.max_size) if args.max_size else float('inf')
        self.allowed_types = set(t.lower().strip() for t in args.types.split(','))
        
        # State
        self.seen_hashes: Set[str] = set()
        self.seen_urls: Set[str] = set()
        self.manifest: Dict = {}
        self.manifest_path = os.path.join(self.output_dir, "manifest.jsonl")
        
        # Concurrency Control
        self.semaphore = asyncio.Semaphore(args.concurrency)
        self.manifest_lock = asyncio.Lock()
        self.robots_cache: Dict[str, Optional[RobotFileParser]] = {}
        self.robots_lock = asyncio.Lock()
        
        # Stats
        self.stats = {"processed": 0, "saved": 0, "skipped": 0, "failed": 0}
        self.stats_lock = asyncio.Lock()
        
        # UA (consistent per session)
        import random
        self.ua = random.choice(MODERN_UAS)
        
        os.makedirs(self.output_dir, exist_ok=True)
        self._load_state()

    @staticmethod
    def _parse_size(size_str: str) -> int:
        """Parse human-readable size (e.g., '10KB') to bytes."""
        if not size_str:
            return 0
        units = {"B": 1, "KB": 1024, "MB": 1024**2, "GB": 1024**3}
        size_str = size_str.upper().strip()
        match = re.match(r'^([\d.]+)\s*([A-Z]+)$', size_str)
        if not match:
            return int(size_str) if size_str.isdigit() else 0
        number, unit = float(match.group(1)), match.group(2)
        return int(number * units.get(unit, 1))

    def _load_state(self):
        """Resume capability: Load existing hashes from manifest and filesystem."""
        # Load JSONL manifest (append-only format)
        if os.path.exists(self.manifest_path):
            try:
                with open(self.manifest_path, 'r') as f:
                    for line in f:
                        line = line.strip()
                        if not line:
                            continue
                        try:
                            entry = json.loads(line)
                            h = entry.get('hash')
                            if h:
                                self.manifest[h] = entry
                                self.seen_hashes.add(h)
                                if 'url' in entry:
                                    self.seen_urls.add(entry['url'])
                        except json.JSONDecodeError:
                            continue
            except Exception as e:
                logger.warning(f"Manifest load failed: {e}")

        # Backward compat: migrate old JSON manifest
        old_manifest = os.path.join(self.output_dir, "manifest.json")
        if os.path.exists(old_manifest) and not self.manifest:
            try:
                with open(old_manifest, 'r') as f:
                    old_data = json.load(f)
                for h, data in old_data.items():
                    self.seen_hashes.add(h)
                    entry = {"hash": h, **data} if isinstance(data, dict) else {"hash": h, "url": data}
                    self.manifest[h] = entry
                    if isinstance(data, dict) and 'url' in data:
                        self.seen_urls.add(data['url'])
                # Migrate to JSONL
                with open(self.manifest_path, 'w') as f:
                    for h, entry in self.manifest.items():
                        f.write(json.dumps(entry) + "\n")
                os.rename(old_manifest, old_manifest + ".bak")
                logger.info("Migrated manifest.json → manifest.jsonl")
            except Exception as e:
                logger.warning(f"Old manifest migration failed: {e}")

        # Filesystem scan fallback
        for fname in os.listdir(self.output_dir):
            if '_' in fname:
                file_hash = fname.split('_')[0]
                if len(file_hash) == 16 and all(c in '0123456789abcdef' for c in file_hash):
                    self.seen_hashes.add(file_hash)

        if self.seen_hashes:
            logger.info(f"Resume: {len(self.seen_hashes)} images already downloaded.")

    async def _save_manifest(self, file_hash: str, url: str, filename: str):
        """O(1) append-only manifest write."""
        entry = {"hash": file_hash, "url": url, "file": filename}
        
        async with self.manifest_lock:
            self.manifest[file_hash] = entry
            # Append single line (no rewrite)
            with open(self.manifest_path, 'a') as f:
                f.write(json.dumps(entry) + "\n")

    async def _check_robots(self, session: aiohttp.ClientSession, url: str) -> bool:
        """Per-domain cached robots.txt check."""
        if not self.args.robots:
            return True
            
        parsed = urlparse(url)
        domain = f"{parsed.scheme}://{parsed.netloc}"
        
        async with self.robots_lock:
            if domain in self.robots_cache:
                rp = self.robots_cache[domain]
                return rp.can_fetch(self.ua, url) if rp else True
        
        # Fetch robots.txt
        rp = RobotFileParser()
        robots_url = f"{domain}/robots.txt"
        try:
            async with session.get(robots_url, timeout=aiohttp.ClientTimeout(total=10)) as resp:
                if resp.status == 200:
                    content = await resp.text()
                    rp.parse(content.splitlines())
                else:
                    rp = None
        except Exception:
            rp = None
        
        async with self.robots_lock:
            self.robots_cache[domain] = rp
        
        return rp.can_fetch(self.ua, url) if rp else True

    async def _stealth_context(self, playwright):
        """Setup browser with anti-detection measures."""
        browser = await playwright.chromium.launch(headless=True)
        context = await browser.new_context(
            user_agent=self.ua,
            viewport={'width': 1920, 'height': 1080},
            locale='en-US',
            timezone_id='America/New_York',
        )
        
        # Anti-detection scripts
        await context.add_init_script("""
            Object.defineProperty(navigator, 'webdriver', {get: () => undefined});
            Object.defineProperty(navigator, 'plugins', {get: () => [1, 2, 3, 4, 5]});
            Object.defineProperty(navigator, 'languages', {get: () => ['en-US', 'en']});
            window.chrome = {runtime: {}};
        """)
        
        return browser, context

    @staticmethod
    def _sanitize_filename(url: str) -> str:
        """Extract and sanitize filename from URL."""
        path = urlparse(url).path
        name = os.path.basename(unquote(path))
        if not name or name == '/':
            name = "image"
        # Remove extension (we'll add correct one later)
        name = os.path.splitext(name)[0]
        # Sanitize
        name = re.sub(r'[^\w\-]', '_', name)
        name = re.sub(r'_+', '_', name).strip('_')
        return name[:50] or "image"

    async def _retry_request(
        self, 
        session: aiohttp.ClientSession, 
        url: str, 
        method: str = 'GET'
    ) -> Optional[aiohttp.ClientResponse]:
        """Exponential backoff retry logic."""
        max_retries = self.args.retries
        base_delay = 1.0
        
        for attempt in range(max_retries + 1):
            try:
                if method == 'HEAD':
                    resp = await session.head(url, allow_redirects=True)
                else:
                    resp = await session.get(url, allow_redirects=True)
                
                if resp.status == 429:  # Rate limited
                    retry_after = int(resp.headers.get('Retry-After', base_delay * (2 ** attempt)))
                    logger.debug(f"Rate limited, waiting {retry_after}s")
                    await asyncio.sleep(retry_after)
                    continue
                    
                if resp.status >= 500 and attempt < max_retries:
                    await asyncio.sleep(base_delay * (2 ** attempt))
                    continue
                    
                return resp
                
            except (aiohttp.ClientError, asyncio.TimeoutError) as e:
                if attempt < max_retries:
                    delay = base_delay * (2 ** attempt)
                    logger.debug(f"Retry {attempt + 1}/{max_retries} for {url}: {e}")
                    await asyncio.sleep(delay)
                else:
                    return None
        return None

    async def process_image(
        self, 
        session: aiohttp.ClientSession, 
        url: str, 
        pbar: tqdm
    ) -> None:
        """
        Core pipeline: Download, hash, validate, save.
        True streaming for memory safety.
        """
        async with self.semaphore:
            try:
                # URL dedupe (fast path)
                if url in self.seen_urls:
                    async with self.stats_lock:
                        self.stats["skipped"] += 1
                    pbar.update(1)
                    return

                # Robots check
                if not await self._check_robots(session, url):
                    pbar.update(1)
                    return

                # Optional delay
                if self.args.delay > 0:
                    await asyncio.sleep(self.args.delay)

                # HEAD check for Content-Length (optional fast-fail)
                if self.min_size > 0:
                    head_resp = await self._retry_request(session, url, 'HEAD')
                    if head_resp:
                        content_length = int(head_resp.headers.get('Content-Length', 0))
                        if 0 < content_length < self.min_size:
                            async with self.stats_lock:
                                self.stats["skipped"] += 1
                            pbar.update(1)
                            return

                # Stream download to temp file + incremental hash
                response = await self._retry_request(session, url)
                if not response or response.status != 200:
                    async with self.stats_lock:
                        self.stats["failed"] += 1
                    pbar.update(1)
                    return

                hasher = hashlib.sha256()
                total_size = 0
                
                # Use temp file for true streaming (memory safe for large files)
                with tempfile.NamedTemporaryFile(delete=False) as tmp:
                    tmp_path = tmp.name
                    async for chunk in response.content.iter_chunked(8192):
                        tmp.write(chunk)
                        hasher.update(chunk)
                        total_size += len(chunk)
                        
                        # Early abort if too large
                        if total_size > self.max_size:
                            break

                # Size validation
                if total_size < self.min_size or total_size > self.max_size:
                    os.unlink(tmp_path)
                    async with self.stats_lock:
                        self.stats["skipped"] += 1
                    pbar.update(1)
                    return

                file_hash = hasher.hexdigest()[:16]

                # Hash dedupe
                if file_hash in self.seen_hashes:
                    os.unlink(tmp_path)
                    async with self.stats_lock:
                        self.stats["skipped"] += 1
                    pbar.update(1)
                    return

                # Validate image and get format
                try:
                    with Image.open(tmp_path) as img:
                        img.verify()
                    # Reopen after verify (PIL requirement)
                    with Image.open(tmp_path) as img:
                        width, height = img.size
                        fmt = img.format.lower() if img.format else None
                        
                    if not fmt:
                        os.unlink(tmp_path)
                        async with self.stats_lock:
                            self.stats["failed"] += 1
                        pbar.update(1)
                        return
                        
                    ext = 'jpg' if fmt == 'jpeg' else fmt
                    
                    # Type filter
                    if ext not in self.allowed_types:
                        os.unlink(tmp_path)
                        async with self.stats_lock:
                            self.stats["skipped"] += 1
                        pbar.update(1)
                        return

                    # Dimension filter
                    if width < self.args.min_width or height < self.args.min_height:
                        os.unlink(tmp_path)
                        async with self.stats_lock:
                            self.stats["skipped"] += 1
                        pbar.update(1)
                        return

                except Exception:
                    os.unlink(tmp_path)
                    async with self.stats_lock:
                        self.stats["failed"] += 1
                    pbar.update(1)
                    return

                # Save
                clean_name = self._sanitize_filename(url)
                filename = f"{file_hash}_{clean_name}.{ext}"
                final_path = os.path.join(self.output_dir, filename)
                
                os.replace(tmp_path, final_path)
                
                self.seen_hashes.add(file_hash)
                self.seen_urls.add(url)
                await self._save_manifest(file_hash, url, filename)
                
                async with self.stats_lock:
                    self.stats["saved"] += 1
                pbar.update(1)

            except Exception as e:
                logger.debug(f"Error processing {url}: {e}")
                async with self.stats_lock:
                    self.stats["failed"] += 1
                pbar.update(1)

    async def extract_urls(self, page: Page, base_url: str) -> Set[str]:
        """
        Comprehensive image URL extraction:
        - img src/data-src/srcset
        - og:image meta
        - CSS backgrounds (excluding data URIs)
        - Direct image links
        """
        urls = set()

        # Scroll to trigger lazy loading
        logger.info("Scrolling page to trigger lazy loading...")
        last_height = await page.evaluate("document.body.scrollHeight")
        no_change = 0
        
        while no_change < 3:
            await page.evaluate("window.scrollTo(0, document.body.scrollHeight)")
            await asyncio.sleep(self.args.delay or 0.5)
            new_height = await page.evaluate("document.body.scrollHeight")
            if new_height == last_height:
                no_change += 1
            else:
                no_change = 0
            last_height = new_height

        # JS extraction (img tags with srcset parsing)
        js_extract = """() => {
            const results = [];
            
            // Parse srcset - pick highest resolution
            const parseSrcset = (srcset) => {
                if (!srcset) return null;
                try {
                    const entries = srcset.split(',').map(s => {
                        const parts = s.trim().split(/\\s+/);
                        const url = parts[0];
                        const desc = parts[1] || '';
                        let size = 0;
                        if (desc.endsWith('w')) size = parseInt(desc);
                        else if (desc.endsWith('x')) size = parseFloat(desc) * 1000;
                        return {url, size};
                    });
                    entries.sort((a, b) => b.size - a.size);
                    return entries[0]?.url || null;
                } catch { return null; }
            };
            
            // <img> tags
            document.querySelectorAll('img').forEach(img => {
                const fromSrcset = parseSrcset(img.getAttribute('srcset'));
                const dataSrc = img.getAttribute('data-src') || 
                               img.getAttribute('data-lazy-src') ||
                               img.getAttribute('data-original');
                const src = img.src;
                
                if (fromSrcset) results.push(fromSrcset);
                if (dataSrc) results.push(dataSrc);
                if (src && !src.startsWith('data:')) results.push(src);
            });
            
            // <source> in <picture>
            document.querySelectorAll('source').forEach(source => {
                const srcset = parseSrcset(source.getAttribute('srcset'));
                if (srcset) results.push(srcset);
            });
            
            // <video poster>
            document.querySelectorAll('video[poster]').forEach(v => {
                results.push(v.getAttribute('poster'));
            });
            
            // og:image meta
            document.querySelectorAll('meta[property="og:image"], meta[name="og:image"]').forEach(meta => {
                const content = meta.getAttribute('content');
                if (content) results.push(content);
            });
            
            // twitter:image meta
            document.querySelectorAll('meta[property="twitter:image"], meta[name="twitter:image"]').forEach(meta => {
                const content = meta.getAttribute('content');
                if (content) results.push(content);
            });
            
            // Direct image links <a href="...jpg">
            const imgExts = /\\.(jpe?g|png|gif|webp|bmp|svg|avif|tiff?)(\\?.*)?$/i;
            document.querySelectorAll('a[href]').forEach(a => {
                const href = a.getAttribute('href');
                if (href && imgExts.test(href)) results.push(href);
            });
            
            return results;
        }"""
        
        js_urls = await page.evaluate(js_extract)
        
        # CSS backgrounds (excluding data URIs)
        css_extract = """() => {
            const results = [];
            const elements = document.querySelectorAll('*');
            elements.forEach(el => {
                const bg = window.getComputedStyle(el).backgroundImage;
                if (bg && bg !== 'none' && bg.startsWith('url(') && !bg.includes('data:')) {
                    const url = bg.replace(/^url\\(['"]?/, '').replace(/['"]?\\)$/, '');
                    if (url) results.push(url);
                }
            });
            return results;
        }"""
        
        css_urls = await page.evaluate(css_extract)
        
        # Regex fallback for URLs in page source (catches JSON blobs)
        html = await page.content()
        regex_pattern = r'https?://[^\s"\'<>]+\.(?:jpe?g|png|gif|webp|avif)(?:\?[^\s"\'<>]*)?'
        regex_urls = re.findall(regex_pattern, html, re.IGNORECASE)
        
        # Normalize all URLs
        all_raw = js_urls + css_urls + regex_urls
        for raw_url in all_raw:
            if not raw_url or raw_url.startswith('data:'):
                continue
            try:
                full_url = urljoin(base_url, raw_url)
                # Clean up URL
                full_url = full_url.split('#')[0]  # Remove fragments
                urls.add(full_url)
            except Exception:
                continue

        return urls

    async def crawl_links(self, page: Page, base_url: str, depth: int) -> Set[str]:
        """Recursive link crawling for --recursive mode."""
        if depth <= 0:
            return set()
            
        parsed_base = urlparse(base_url)
        # Strip www. to avoid missing subdomains like images.example.com
        base_domain = parsed_base.netloc.lstrip('www.')
        
        # Extract same-domain links
        links = await page.evaluate("""(baseDomain) => {
            return Array.from(document.querySelectorAll('a[href]'))
                .map(a => a.href)
                .filter(href => {
                    try {
                        const url = new URL(href);
                        const host = url.hostname.replace(/^www\\./, '');
                        return host === baseDomain || host.endsWith('.' + baseDomain);
                    } catch { return false; }
                });
        }""", base_domain)
        
        return set(links)

    async def run(self):
        """Main execution: Browser phase → Download phase."""
        all_urls = set()
        pages_to_crawl = [(self.args.url, self.args.depth if self.args.recursive else 0)]
        visited_pages = set()
        
        # PHASE 1: Browser extraction
        async with async_playwright() as p:
            browser, context = await self._stealth_context(p)
            
            try:
                while pages_to_crawl:
                    current_url, current_depth = pages_to_crawl.pop(0)
                    
                    if current_url in visited_pages:
                        continue
                    visited_pages.add(current_url)
                    
                    logger.info(f"Extracting: {current_url} (depth={current_depth})")
                    page = await context.new_page()
                    
                    try:
                        await page.goto(current_url, wait_until="networkidle", timeout=60000)
                        
                        # Extract images
                        page_urls = await self.extract_urls(page, current_url)
                        all_urls.update(page_urls)
                        logger.info(f"Found {len(page_urls)} image URLs on {current_url}")
                        
                        # Recursive crawl
                        if self.args.recursive and current_depth > 0:
                            links = await self.crawl_links(page, current_url, current_depth)
                            for link in links:
                                if link not in visited_pages:
                                    pages_to_crawl.append((link, current_depth - 1))
                                    
                    except Exception as e:
                        logger.warning(f"Failed to process {current_url}: {e}")
                    finally:
                        await page.close()
                        
            finally:
                await browser.close()

        if not all_urls:
            logger.warning("No image URLs found.")
            return

        # Filter already-seen URLs
        new_urls = [u for u in all_urls if u not in self.seen_urls]
        logger.info(f"Total: {len(all_urls)} URLs, New: {len(new_urls)} to process")

        if not new_urls:
            logger.info("All images already downloaded.")
            return

        # PHASE 2: Async download
        connector = aiohttp.TCPConnector(
            limit=self.args.concurrency * 2,
            limit_per_host=self.args.concurrency,
            ssl=None if self.args.insecure else True
        )
        timeout = aiohttp.ClientTimeout(total=60, connect=10)
        headers = {"User-Agent": self.ua, "Accept": "image/*,*/*"}
        
        async with aiohttp.ClientSession(
            connector=connector, 
            timeout=timeout, 
            headers=headers
        ) as session:
            pbar = tqdm(total=len(new_urls), desc="Downloading", unit="img")
            
            tasks = [self.process_image(session, url, pbar) for url in new_urls]
            await asyncio.gather(*tasks, return_exceptions=True)
            
            pbar.close()

        # Final stats
        logger.info(
            f"Complete: {self.stats['saved']} saved, "
            f"{self.stats['skipped']} skipped, "
            f"{self.stats['failed']} failed"
        )


def main():
    parser = argparse.ArgumentParser(
        description="Stealth Web Image Downloader — Part of Unified Pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    
    parser.add_argument("url", help="Target URL to scrape")
    parser.add_argument("-o", "--output", default="./downloads", help="Output directory")
    parser.add_argument("-c", "--concurrency", type=int, default=20, help="Max concurrent downloads")
    parser.add_argument("-d", "--delay", type=float, default=0.0, help="Delay between requests (seconds)")
    parser.add_argument("--min-size", default="10KB", help="Minimum file size (e.g., 10KB, 1MB)")
    parser.add_argument("--max-size", default="50MB", help="Maximum file size")
    parser.add_argument("-t", "--types", default="jpg,png,webp,gif", help="Allowed image types (comma-separated)")
    parser.add_argument("--min-width", type=int, default=100, help="Minimum image width (pixels)")
    parser.add_argument("--min-height", type=int, default=100, help="Minimum image height (pixels)")
    parser.add_argument("-r", "--recursive", action="store_true", help="Recursively crawl linked pages")
    parser.add_argument("--depth", type=int, default=1, help="Recursion depth (with --recursive)")
    parser.add_argument("--retries", type=int, default=3, help="Max retries per image")
    parser.add_argument("--robots", action="store_true", help="Respect robots.txt")
    parser.add_argument("--insecure", action="store_true", help="Disable SSL verification")
    parser.add_argument("-v", "--verbose", action="store_true", help="Verbose output")
    
    args = parser.parse_args()
    
    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)
    
    # Windows event loop fix
    if sys.platform == 'win32':
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    
    asyncio.run(AsyncDownloader(args).run())


if __name__ == "__main__":
    main()
