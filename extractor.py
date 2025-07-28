import json
import os
import re
from typing import List, Dict, Any, Tuple
from datetime import datetime
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import fitz  # PyMuPDF

class PersonaDrivenAnalyzer:
    def __init__(self):
        # Load lightweight sentence transformer model
        self.model = SentenceTransformer('all-MiniLM-L6-v2')  # 90MB model
        
        # Domain-specific keywords for different personas
        self.domain_keywords = {
            'researcher': ['methodology', 'experiment', 'results', 'analysis', 'findings', 'literature', 'study'],
            'student': ['definition', 'example', 'concept', 'explanation', 'theory', 'practice', 'learn'],
            'analyst': ['trend', 'data', 'performance', 'metrics', 'comparison', 'forecast', 'insight'],
            'executive': ['strategy', 'overview', 'summary', 'impact', 'decision', 'recommendation'],
            'engineer': ['implementation', 'technical', 'architecture', 'design', 'specification', 'system']
        }
    
    def analyze_documents(self, documents_dir: str, persona: str, job_description: str) -> Dict[str, Any]:
        """Main analysis function"""
        try:
            # Load and process documents
            documents = self._load_documents(documents_dir)
            
            # Extract sections from all documents
            all_sections = []
            for doc_info in documents:
                sections = self._extract_document_sections(doc_info)
                all_sections.extend(sections)
            
            # Rank sections by relevance
            ranked_sections = self._rank_sections(all_sections, persona, job_description)
            
            # Extract sub-sections for top sections
            top_sections = ranked_sections[:10]  # Top 10 sections
            enriched_sections = self._enrich_with_subsections(top_sections)
            
            # Format output
            return self._format_output(documents, persona, job_description, enriched_sections)
            
        except Exception as e:
            print(f"Error in analysis: {str(e)}")
            return self._create_empty_output(persona, job_description)
    
    def _load_documents(self, documents_dir: str) -> List[Dict[str, Any]]:
        """Load all PDF documents from directory"""
        documents = []
        
        for filename in os.listdir(documents_dir):
            if filename.lower().endswith('.pdf'):
                filepath = os.path.join(documents_dir, filename)
                try:
                    doc = fitz.open(filepath)
                    documents.append({
                        'filename': filename,
                        'filepath': filepath,
                        'doc': doc,
                        'page_count': len(doc)
                    })
                except Exception as e:
                    print(f"Error loading {filename}: {str(e)}")
                    continue
        
        return documents
    
    def _extract_document_sections(self, doc_info: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Extract sections from a single document"""
        sections = []
        doc = doc_info['doc']
        filename = doc_info['filename']
        
        current_section = {
            'document': filename,
            'section_title': 'Introduction',
            'page_number': 1,
            'content': '',
            'start_page': 1
        }
        
        for page_num in range(len(doc)):
            page = doc[page_num]
            text = page.get_text()
            
            # Look for section breaks (headings)
            lines = text.split('\n')
            page_content = []
            
            for line in lines:
                line = line.strip()
                if not line:
                    continue
                    
                # Check if line is a heading
                if self._is_section_heading(line):
                    # Save current section if it has content
                    if current_section['content'].strip():
                        current_section['content'] = '\n'.join(page_content)
                        sections.append(current_section.copy())
                    
                    # Start new section
                    current_section = {
                        'document': filename,
                        'section_title': line,
                        'page_number': page_num + 1,
                        'content': '',
                        'start_page': page_num + 1
                    }
                    page_content = []
                else:
                    page_content.append(line)
            
            # Add page content to current section
            if page_content:
                current_section['content'] += '\n' + '\n'.join(page_content)
        
        # Add final section
        if current_section['content'].strip():
            sections.append(current_section)
        
        return sections
    
    def _is_section_heading(self, line: str) -> bool:
        """Determine if a line is a section heading"""
        if len(line) < 3 or len(line) > 100:
            return False
            
        # Check for numbering patterns
        if re.match(r'^\d+\.?\s+[A-Z]', line):
            return True
            
        # Check for title case and reasonable length
        if line.istitle() and len(line.split()) <= 8:
            return True
            
        # Check for all caps headings
        if line.isupper() and len(line.split()) <= 6:
            return True
            
        return False
    
    def _rank_sections(self, sections: List[Dict[str, Any]], persona: str, job_description: str) -> List[Dict[str, Any]]:
        """Rank sections by relevance to persona and job"""
        if not sections:
            return []
        
        # Create persona context
        persona_context = f"{persona} {job_description}"
        persona_embedding = self.model.encode([persona_context])
        
        # Calculate relevance scores
        for section in sections:
            section_text = f"{section['section_title']} {section['content'][:1000]}"  # Limit content length
            section_embedding = self.model.encode([section_text])
            
            # Semantic similarity
            similarity = cosine_similarity(persona_embedding, section_embedding)[0][0]
            
            # Domain-specific boost
            domain_score = self._calculate_domain_score(section_text, persona.lower())
            
            # Content quality score
            quality_score = self._calculate_content_quality(section['content'])
            
            # Combined score
            final_score = (similarity * 0.5) + (domain_score * 0.3) + (quality_score * 0.2)
            section['relevance_score'] = final_score
        
        # Sort by relevance score
        return sorted(sections, key=lambda x: x['relevance_score'], reverse=True)
    
    def _calculate_domain_score(self, text: str, persona: str) -> float:
        """Calculate domain-specific relevance score"""
        text_lower = text.lower()
        
        # Find matching persona keywords
        matching_keywords = []
        for domain, keywords in self.domain_keywords.items():
            if domain in persona:
                matching_keywords.extend(keywords)
        
        if not matching_keywords:
            # Default keywords for unknown personas
            matching_keywords = ['important', 'key', 'main', 'primary', 'significant']
        
        # Count keyword occurrences
        keyword_count = sum(1 for keyword in matching_keywords if keyword in text_lower)
        
        # Normalize by text length
        return min(keyword_count / max(len(text.split()) / 100, 1), 1.0)
    
    def _calculate_content_quality(self, content: str) -> float:
        """Calculate content quality score"""
        if not content:
            return 0.0
        
        # Length score (prefer substantial content)
        length_score = min(len(content.split()) / 200, 1.0)
        
        # Sentence structure score
        sentences = content.split('.')
        sentence_score = min(len(sentences) / 10, 1.0)
        
        # Information density (presence of numbers, technical terms)
        info_density = (
            len(re.findall(r'\d+', content)) / 100 +
            len(re.findall(r'[A-Z]{2,}', content)) / 20
        )
        info_score = min(info_density, 1.0)
        
        return (length_score * 0.4) + (sentence_score * 0.3) + (info_score * 0.3)
    
    def _enrich_with_subsections(self, sections: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Extract and analyze subsections from top sections"""
        enriched_sections = []
        
        for i, section in enumerate(sections):
            # Extract subsections
            subsections = self._extract_subsections(section['content'])
            
            section_output = {
                'document': section['document'],
                'page_number': section['page_number'],
                'section_title': section['section_title'],
                'importance_rank': i + 1,
                'subsections': []
            }
            
            # Add top subsections
            for j, subsection in enumerate(subsections[:3]):  # Top 3 subsections
                section_output['subsections'].append({
                    'document': section['document'],
                    'refined_text': subsection['text'][:500],  # Limit text length
                    'page_number': section['page_number'],
                    'relevance_rank': j + 1
                })
            
            enriched_sections.append(section_output)
        
        return enriched_sections
    
    def _extract_subsections(self, content: str) -> List[Dict[str, Any]]:
        """Extract subsections from content"""
        paragraphs = content.split('\n\n')
        subsections = []
        
        for paragraph in paragraphs:
            paragraph = paragraph.strip()
            if len(paragraph) > 100:  # Substantial content
                subsections.append({
                    'text': paragraph,
                    'length': len(paragraph.split())
                })
        
        # Sort by length (prefer substantial paragraphs)
        return sorted(subsections, key=lambda x: x['length'], reverse=True)
    
    def _format_output(self, documents: List[Dict[str, Any]], persona: str, 
                      job_description: str, sections: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Format final output according to specification"""
        return {
            'metadata': {
                'input_documents': [doc['filename'] for doc in documents],
                'persona': persona,
                'job_to_be_done': job_description,
                'processing_timestamp': datetime.now().isoformat()
            },
            'extracted_sections': sections
        }
    
    def _create_empty_output(self, persona: str, job_description: str) -> Dict[str, Any]:
        """Create empty output structure for error cases"""
        return {
            'metadata': {
                'input_documents': [],
                'persona': persona,
                'job_to_be_done': job_description,
                'processing_timestamp': datetime.now().isoformat()
            },
            'extracted_sections': []
        }

def main():
    """Main processing function"""
    input_dir = r"D:\AdobeHackthon_B\inputs\Collection 2\PDFs"
    output_dir = r"D:\AdobeHackthon_B\outputs\Collection 2\AnalysisOutput"
    
    # Ensure output directory exists
    os.makedirs(output_dir, exist_ok=True)
    
    # Read persona and job description from input files
    persona_file = os.path.join(input_dir, "persona.txt")
    job_file = os.path.join(input_dir, "job_description.txt")
    
    try:
        with open(persona_file, 'r', encoding='utf-8') as f:
            persona = f.read().strip()
    except FileNotFoundError:
        persona = "Researcher"  # Default persona
    
    try:
        with open(job_file, 'r', encoding='utf-8') as f:
            job_description = f.read().strip()
    except FileNotFoundError:
        job_description = "Analyze and summarize key findings"  # Default job
    
    # Initialize analyzer
    analyzer = PersonaDrivenAnalyzer()
    
    # Process documents
    result = analyzer.analyze_documents(input_dir, persona, job_description)
    
    # Save output
    output_path = os.path.join(output_dir, "analysis_result.json")
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    
    print(f"Analysis complete. Results saved to {output_path}")

if __name__ == "__main__":
    main()