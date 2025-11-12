"""
Website scraper module for extracting content from websites.
"""

import requests
from bs4 import BeautifulSoup
from typing import List, Dict, Optional
from urllib.parse import urljoin, urlparse
import time
import json
from pathlib import Path


class WebsiteScraper:
    """Scrape and extract content from websites."""
    
    def __init__(self, base_url: str, max_pages: int = 50):
        """
        Initialize the scraper.
        
        Args:
            base_url: The base URL of the website to scrape
            max_pages: Maximum number of pages to scrape
        """
        self.base_url = base_url
        self.max_pages = max_pages
        self.visited_urls = set()
        self.domain = urlparse(base_url).netloc
        
    def is_valid_url(self, url: str) -> bool:
        """Check if URL belongs to the same domain."""
        parsed = urlparse(url)
        return parsed.netloc == self.domain
    
    def get_page_content(self, url: str) -> Optional[Dict[str, str]]:
        """
        Fetch and parse a single page.
        
        Args:
            url: URL to scrape
            
        Returns:
            Dictionary with page content or None if failed
        """
        try:
            response = requests.get(url, timeout=10)
            response.raise_for_status()
            
            soup = BeautifulSoup(response.content, 'html.parser')
            
            # Remove script and style elements
            for element in soup(['script', 'style', 'nav', 'footer', 'header']):
                element.decompose()
            
            # Extract title
            title = soup.find('title')
            title_text = title.get_text().strip() if title else ''
            
            # Extract main content
            main_content = soup.find('main') or soup.find('article') or soup.find('body')
            
            # Extract text
            text = main_content.get_text(separator='\n', strip=True) if main_content else ''
            
            # Clean up text
            lines = [line.strip() for line in text.split('\n') if line.strip()]
            clean_text = '\n'.join(lines)
            
            # Extract meta description
            meta_desc = soup.find('meta', attrs={'name': 'description'})
            description = meta_desc.get('content', '') if meta_desc else ''
            
            return {
                'url': url,
                'title': title_text,
                'description': description,
                'content': clean_text,
                'length': len(clean_text)
            }
            
        except Exception as e:
            print(f"Error scraping {url}: {e}")
            return None
    
    def get_links(self, url: str) -> List[str]:
        """Extract all links from a page."""
        try:
            response = requests.get(url, timeout=10)
            soup = BeautifulSoup(response.content, 'html.parser')
            
            links = []
            for link in soup.find_all('a', href=True):
                absolute_url = urljoin(url, link['href'])
                # Only include HTTP(S) links from same domain
                if absolute_url.startswith('http') and self.is_valid_url(absolute_url):
                    # Remove fragments
                    clean_url = absolute_url.split('#')[0]
                    links.append(clean_url)
            
            return list(set(links))
        except Exception as e:
            print(f"Error getting links from {url}: {e}")
            return []
    
    def scrape_website(self) -> List[Dict[str, str]]:
        """
        Scrape the entire website.
        
        Returns:
            List of page content dictionaries
        """
        pages_to_visit = [self.base_url]
        scraped_pages = []
        
        print(f"Starting scrape of {self.base_url}")
        
        while pages_to_visit and len(self.visited_urls) < self.max_pages:
            current_url = pages_to_visit.pop(0)
            
            if current_url in self.visited_urls:
                continue
            
            print(f"Scraping ({len(self.visited_urls) + 1}/{self.max_pages}): {current_url}")
            
            # Scrape page content
            page_data = self.get_page_content(current_url)
            if page_data:
                scraped_pages.append(page_data)
            
            self.visited_urls.add(current_url)
            
            # Get new links
            if len(self.visited_urls) < self.max_pages:
                new_links = self.get_links(current_url)
                for link in new_links:
                    if link not in self.visited_urls and link not in pages_to_visit:
                        pages_to_visit.append(link)
            
            # Be polite - wait between requests
            time.sleep(0.5)
        
        print(f"\nScraping complete! Scraped {len(scraped_pages)} pages.")
        return scraped_pages
    
    def save_to_file(self, pages: List[Dict[str, str]], filepath: str):
        """Save scraped pages to JSON file."""
        Path(filepath).parent.mkdir(parents=True, exist_ok=True)
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(pages, f, indent=2, ensure_ascii=False)
        print(f"Data saved to {filepath}")


if __name__ == "__main__":
    # Test the scraper
    scraper = WebsiteScraper("https://www.tundratechnical.ca/", max_pages=20)
    pages = scraper.scrape_website()
    scraper.save_to_file(pages, "data/raw/scraped_pages.json")