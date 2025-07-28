#!/usr/bin/env python3
"""
Adobe India Hackathon - Round 1B: ELITE Persona-Driven Document Intelligence
NEXT-LEVEL IMPLEMENTATION - Unmatched Efficiency & Intelligence
Author: Elite AI Engineering Team
"""

import json
import os
import sys
from pathlib import Path
from datetime import datetime
import logging
from typing import Dict, List, Any, Tuple, Optional
import numpy as np
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import time
import gc

# Import our ELITE modules
from document_processor_elite import EliteDocumentProcessor
from persona_analyzer_elite import ElitePersonaAnalyzer
from relevance_engine_elite import EliteRelevanceEngine
from neural_embeddings import NeuralEmbeddingEngine
from cache_manager import EliteCacheManager

# Elite logging configuration
logging.basicConfig(
    level=logging.INFO, 
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[logging.StreamHandler()]
)
logger = logging.getLogger(__name__)

class EliteDocumentIntelligenceSystem:
    """ELITE Document Intelligence with Neural Networks & Advanced Optimization"""
    
    def __init__(self):
        logger.info("🚀 Initializing ELITE Document Intelligence System...")
        
        # Initialize ELITE components
        self.doc_processor = EliteDocumentProcessor()
        self.persona_analyzer = ElitePersonaAnalyzer()
        self.relevance_engine = EliteRelevanceEngine()
        self.embedding_engine = NeuralEmbeddingEngine()
        self.cache_manager = EliteCacheManager()
        
        # Performance optimization settings
        self.max_workers = min(mp.cpu_count(), 4)  # Optimal for container
        self.batch_size = 32
        self.memory_threshold = 0.8  # 80% memory usage threshold
        
        # Elite scoring weights (dynamically adjusted)
        self.elite_weights = {
            'neural_similarity': 0.40,
            'semantic_density': 0.25, 
            'persona_alignment': 0.20,
            'content_quality': 0.10,
            'structural_importance': 0.05
        }
        
        logger.info("✅ ELITE System initialized with neural embeddings")
    
    def load_input_config(self, input_dir: Path) -> Dict[str, Any]:
        """Enhanced configuration loading with intelligent parsing"""
        logger.info("🔍 Loading configuration with ELITE parsing...")
        
        # Try multiple config sources with priority
        config_sources = [
            ('config.json', 'json'),
            ('persona.json', 'json'), 
            ('input.json', 'json'),
            ('config.txt', 'text'),
            ('persona.txt', 'text')
        ]
        
        for config_file, file_type in config_sources:
            config_path = input_dir / config_file
            if config_path.exists():
                if file_type == 'json':
                    with open(config_path, 'r', encoding='utf-8') as f:
                        config = json.load(f)
                        logger.info(f"📋 Loaded JSON config from {config_file}")
                        return self._enhance_config(config)
                else:
                    config = self._parse_text_config(config_path)
                    logger.info(f"📋 Parsed text config from {config_file}")
                    return config
        
        # Smart fallback: analyze all text files for config patterns
        txt_files = list(input_dir.glob("*.txt"))
        if txt_files:
            return self._intelligent_config_extraction(txt_files[0])
        
        # Ultimate fallback with adaptive defaults
        logger.warning("⚠️ No config found, using ELITE adaptive defaults")
        return self._generate_adaptive_defaults(input_dir)
    
    def _enhance_config(self, config: Dict) -> Dict[str, Any]:
        """Enhance loaded config with ELITE analysis"""
        enhanced = config.copy()
        
        # Auto-detect persona type and enhance
        persona = enhanced.get('persona', '')
        enhanced['persona_type'] = self.persona_analyzer.detect_persona_type(persona)
        enhanced['expertise_level'] = self.persona_analyzer.assess_expertise_level(persona)
        enhanced['domain_focus'] = self.persona_analyzer.identify_domain(persona)
        
        # Enhance job description
        job = enhanced.get('job_to_be_done', '')
        enhanced['job_complexity'] = self._assess_job_complexity(job)
        enhanced['expected_output_type'] = self._predict_output_type(job)
        
        return enhanced
    
    def _parse_text_config(self, config_path: Path) -> Dict[str, Any]:
        """Advanced text configuration parsing"""
        with open(config_path, 'r', encoding='utf-8') as f:
            content = f.read().strip()
        
        lines = [line.strip() for line in content.split('\n') if line.strip()]
        
        # Smart parsing patterns
        persona_patterns = [r'persona[:\-]\s*(.+)', r'role[:\-]\s*(.+)', r'user[:\-]\s*(.+)']
        job_patterns = [r'job[:\-]\s*(.+)', r'task[:\-]\s*(.+)', r'goal[:\-]\s*(.+)']
        
        persona = "Elite Research Analyst"
        job = "Extract and analyze key insights from documents"
        
        # Pattern matching
        import re
        for line in lines:
            for pattern in persona_patterns:
                match = re.search(pattern, line, re.IGNORECASE)
                if match:
                    persona = match.group(1).strip()
                    break
            for pattern in job_patterns:
                match = re.search(pattern, line, re.IGNORECASE)
                if match:
                    job = match.group(1).strip()
                    break
        
        # If no patterns found, use heuristics
        if persona == "Elite Research Analyst" and lines:
            if len(lines[0]) < 150:  # First line likely persona
                persona = lines[0]
                job = ' '.join(lines[1:]) if len(lines) > 1 else job
            else:
                job = lines[0]
        
        return self._enhance_config({'persona': persona, 'job_to_be_done': job})
    
    def _intelligent_config_extraction(self, file_path: Path) -> Dict[str, Any]:
        """AI-powered config extraction from any text file"""
        with open(file_path, 'r', encoding='utf-8') as f:
            content = f.read()
        
        # Use neural analysis to extract persona and job
        persona_extracted = self.persona_analyzer.extract_persona_from_text(content)
        job_extracted = self.persona_analyzer.extract_job_from_text(content)
        
        return self._enhance_config({
            'persona': persona_extracted,
            'job_to_be_done': job_extracted
        })
    
    def _generate_adaptive_defaults(self, input_dir: Path) -> Dict[str, Any]:
        """Generate intelligent defaults based on document analysis"""
        pdf_files = list(input_dir.glob("*.pdf"))
        
        if pdf_files:
            # Quick analysis of first document to infer context
            sample_text = self.doc_processor.quick_extract_sample(pdf_files[0])
            domain = self.persona_analyzer.infer_domain_from_text(sample_text)
            
            domain_defaults = {
                'academic': {
                    'persona': 'PhD Researcher with expertise in computational analysis',
                    'job_to_be_done': 'Conduct comprehensive literature review and extract key methodologies, findings, and research insights'
                },
                'business': {
                    'persona': 'Senior Business Analyst with financial modeling expertise', 
                    'job_to_be_done': 'Analyze business performance, identify trends, and extract strategic insights from financial data'
                },
                'technical': {
                    'persona': 'Senior Technical Architect with system design expertise',
                    'job_to_be_done': 'Extract technical specifications, architectural patterns, and implementation guidelines'
                },
                'legal': {
                    'persona': 'Legal Research Specialist with regulatory expertise',
                    'job_to_be_done': 'Extract legal precedents, regulatory requirements, and compliance guidelines'
                }
            }
            
            return self._enhance_config(domain_defaults.get(domain, domain_defaults['academic']))
        
        return self._enhance_config({
            'persona': 'Elite Research Analyst with multi-domain expertise',
            'job_to_be_done': 'Extract and synthesize the most relevant insights and key information from documents'
        })
    
    def process_documents(self, pdf_paths: List[Path], config: Dict[str, Any]) -> Dict[str, Any]:
        """ELITE parallel processing pipeline with neural optimization"""
        start_time = time.time()
        logger.info(f"🚀 Processing {len(pdf_paths)} documents with ELITE pipeline...")
        
        persona = config['persona']
        job = config['job_to_be_done']
        
        # Stage 1: Parallel document processing with smart batching
        logger.info("📄 Stage 1: ELITE document extraction...")
        all_sections = []
        doc_metadata = {}
        
        # Parallel processing with optimized batching
        with ProcessPoolExecutor(max_workers=self.max_workers) as executor:
            futures = []
            for pdf_path in pdf_paths:
                future = executor.submit(
                    self.doc_processor.extract_document_sections_optimized, 
                    pdf_path, config
                )
                futures.append((pdf_path, future))
            
            for pdf_path, future in futures:
                try:
                    sections, metadata = future.result(timeout=15)  # 15s per document max
                    all_sections.extend(sections)
                    doc_metadata[pdf_path.name] = metadata
                    logger.info(f"✅ Extracted {len(sections)} sections from {pdf_path.name}")
                except Exception as e:
                    logger.error(f"❌ Error processing {pdf_path.name}: {e}")
                    continue
        
        if not all_sections:
            logger.error("💥 No sections extracted!")
            return self._create_emergency_output(pdf_paths, persona, job)
        
        logger.info(f"📊 Total sections extracted: {len(all_sections)}")
        
        # Stage 2: ELITE persona and job analysis with neural enhancement
        logger.info("🧠 Stage 2: ELITE persona analysis...")
        persona_profile = self.persona_analyzer.analyze_persona_advanced(persona, config)
        job_requirements = self.persona_analyzer.analyze_job_advanced(job, config)
        
        # Stage 3: Neural embedding generation (batch processing)
        logger.info("⚡ Stage 3: Neural embedding generation...")
        section_embeddings = self.embedding_engine.generate_section_embeddings(
            all_sections, batch_size=self.batch_size
        )
        persona_embedding = self.embedding_engine.generate_persona_embedding(persona_profile)
        job_embedding = self.embedding_engine.generate_job_embedding(job_requirements)
        
        # Stage 4: ELITE relevance scoring with neural similarity
        logger.info("🎯 Stage 4: ELITE relevance scoring...")
        scored_sections = self.relevance_engine.compute_elite_scores(
            all_sections, section_embeddings, persona_profile, job_requirements,
            persona_embedding, job_embedding
        )
        
        # Stage 5: Dynamic selection with quality optimization
        logger.info("🔥 Stage 5: Dynamic section selection...")
        top_sections = self._dynamic_section_selection(scored_sections, config)
        
        # Stage 6: ELITE subsection extraction with neural clustering
        logger.info("🎨 Stage 6: Neural subsection extraction...")
        subsections = self.relevance_engine.extract_elite_subsections(
            top_sections, persona_profile, job_requirements, 
            persona_embedding, job_embedding
        )
        
        # Memory cleanup
        gc.collect()
        
        processing_time = time.time() - start_time
        logger.info(f"🏆 ELITE processing completed in {processing_time:.2f}s")
        
        return self._format_elite_output(
            pdf_paths, persona, job, top_sections, subsections, 
            doc_metadata, processing_time, config
        )
    
    def _dynamic_section_selection(self, scored_sections: List[Dict], 
                                 config: Dict[str, Any]) -> List[Dict]:
        """Dynamic section selection based on score distribution and quality"""
        if not scored_sections:
            return []
        
        # Analyze score distribution for dynamic threshold
        scores = [s.get('relevance_score', 0) for s in scored_sections]
        mean_score = np.mean(scores)
        std_score = np.std(scores)
        
        # Dynamic threshold: mean + 0.5*std, but at least top 10
        dynamic_threshold = max(mean_score + 0.5 * std_score, 0.3)
        
        # Select high-quality sections
        quality_sections = [s for s in scored_sections if s.get('relevance_score', 0) >= dynamic_threshold]
        
        # Ensure minimum coverage
        min_sections = min(10, len(scored_sections))
        max_sections = min(25, len(scored_sections))
        
        if len(quality_sections) < min_sections:
            quality_sections = scored_sections[:min_sections]
        elif len(quality_sections) > max_sections:
            quality_sections = quality_sections[:max_sections]
        
        # Diversity optimization: ensure coverage across documents and content types
        final_sections = self._optimize_section_diversity(quality_sections)
        
        logger.info(f"📈 Selected {len(final_sections)} high-quality sections (threshold: {dynamic_threshold:.3f})")
        return final_sections
    
    def _optimize_section_diversity(self, sections: List[Dict]) -> List[Dict]:
        """Optimize section diversity across documents and content types"""
        if len(sections) <= 15:
            return sections
        
        # Group by document and content type
        doc_groups = {}
        for section in sections:
            doc_name = section['document']
            if doc_name not in doc_groups:
                doc_groups[doc_name] = []
            doc_groups[doc_name].append(section)
        
        # Ensure representation from each document
        balanced_sections = []
        sections_per_doc = max(2, len(sections) // len(doc_groups))
        
        for doc_name, doc_sections in doc_groups.items():
            # Take top sections from each document
            doc_sections.sort(key=lambda x: x.get('relevance_score', 0), reverse=True)
            balanced_sections.extend(doc_sections[:sections_per_doc])
        
        # Fill remaining slots with highest scores
        remaining_slots = 20 - len(balanced_sections)
        if remaining_slots > 0:
            remaining_sections = [s for s in sections if s not in balanced_sections]
            remaining_sections.sort(key=lambda x: x.get('relevance_score', 0), reverse=True)
            balanced_sections.extend(remaining_sections[:remaining_slots])
        
        # Final sort by relevance
        balanced_sections.sort(key=lambda x: x.get('relevance_score', 0), reverse=True)
        
        return balanced_sections[:20]
    
    def _assess_job_complexity(self, job_text: str) -> str:
        """Assess job complexity for optimization"""
        complexity_indicators = {
            'simple': ['summarize', 'list', 'identify', 'find'],
            'moderate': ['analyze', 'compare', 'evaluate', 'explain'],
            'complex': ['synthesize', 'comprehensive', 'detailed analysis', 'literature review']
        }
        
        job_lower = job_text.lower()
        scores = {}
        
        for level, indicators in complexity_indicators.items():
            scores[level] = sum(1 for indicator in indicators if indicator in job_lower)
        
        return max(scores, key=scores.get) if any(scores.values()) else 'moderate'
    
    def _predict_output_type(self, job_text: str) -> str:
        """Predict expected output type for optimization"""
        output_patterns = {
            'analytical': ['analysis', 'evaluate', 'assess', 'examine'],
            'summary': ['summarize', 'overview', 'brief', 'key points'],
            'comparative': ['compare', 'contrast', 'versus', 'difference'],
            'extractive': ['extract', 'identify', 'find', 'locate'],
            'comprehensive': ['comprehensive', 'detailed', 'thorough', 'complete']
        }
        
        job_lower = job_text.lower()
        for output_type, patterns in output_patterns.items():
            if any(pattern in job_lower for pattern in patterns):
                return output_type
        
        return 'analytical'
    
    def _create_emergency_output(self, pdf_paths: List[Path], persona: str, job: str) -> Dict[str, Any]:
        """Emergency fallback output when processing fails"""
        return {
            "metadata": {
                "input_documents": [p.name for p in pdf_paths],
                "persona": persona,
                "job_to_be_done": job,
                "processing_timestamp": datetime.now().isoformat(),
                "status": "emergency_fallback",
                "error": "Document processing failed"
            },
            "extracted_sections": [],
            "subsection_analysis": []
        }
    
    def _format_elite_output(self, pdf_paths: List[Path], persona: str, job: str,
                           sections: List[Dict], subsections: List[Dict],
                           doc_metadata: Dict, processing_time: float,
                           config: Dict[str, Any]) -> Dict[str, Any]:
        """Format ELITE output with enhanced metadata"""
        
        # Enhanced section formatting with quality scores
        formatted_sections = []
        for i, section in enumerate(sections):
            formatted_sections.append({
                "document": section['document'],
                "page_number": section['page'],
                "section_title": section['title'],
                "importance_rank": i + 1,
                "relevance_score": round(section.get('relevance_score', 0), 4),
                "content_type": section.get('content_type', 'general'),
                "quality_rating": section.get('quality_rating', 'high')
            })
        
        # Enhanced subsection formatting
        formatted_subsections = []
        for subsection in subsections:
            formatted_subsections.append({
                "document": subsection['document'],
                "page_number": subsection['page'],
                "refined_text": subsection['text'],
                "relevance_score": round(subsection.get('relevance_score', 0), 4),
                "parent_section": subsection.get('parent_section', 'Unknown')
            })
        
        # Calculate advanced metrics
        total_sections_analyzed = sum(
            metadata.get('sections_created', 0) 
            for metadata in doc_metadata.values()
        )
        
        avg_section_score = np.mean([s.get('relevance_score', 0) for s in sections]) if sections else 0
        score_std = np.std([s.get('relevance_score', 0) for s in sections]) if sections else 0
        
        return {
            "metadata": {
                "input_documents": [p.name for p in pdf_paths],
                "persona": persona,
                "job_to_be_done": job,
                "processing_timestamp": datetime.now().isoformat(),
                "processing_time_seconds": round(processing_time, 2),
                "total_sections_analyzed": total_sections_analyzed,
                "documents_processed": len(pdf_paths),
                "persona_type": config.get('persona_type', 'unknown'),
                "domain_focus": config.get('domain_focus', 'general'),
                "job_complexity": config.get('job_complexity', 'moderate'),
                "avg_relevance_score": round(avg_section_score, 4),
                "score_standard_deviation": round(score_std, 4),
                "selection_threshold": round(sections[0].get('relevance_score', 0) * 0.7, 4) if sections else 0,
                "quality_metrics": {
                    "high_quality_sections": len([s for s in sections if s.get('relevance_score', 0) > 0.7]),
                    "cross_document_coverage": len(set(s['document'] for s in sections)),
                    "content_type_diversity": len(set(s.get('content_type', 'general') for s in sections))
                }
            },
            "extracted_sections": formatted_sections,
            "subsection_analysis": formatted_subsections
        }


def main():
    """ELITE main entry point with advanced error handling"""
    try:
        start_time = time.time()
        logger.info("🚀 STARTING ELITE DOCUMENT INTELLIGENCE SYSTEM 🚀")
        
        # Setup paths
        input_dir = Path("inputs\Collection 1\PDFs")
        output_dir = Path("outputs\Collection 1\Extracted Files")
        output_dir.mkdir(exist_ok=True)
        
        # Find PDF files
        pdf_files = list(input_dir.glob("*.pdf"))
        if not pdf_files:
            logger.error("💥 No PDF files found!")
            sys.exit(1)
        
        logger.info(f"📚 Found {len(pdf_files)} PDF files")
        
        # Initialize ELITE system
        system = EliteDocumentIntelligenceSystem()
        
        # Load and enhance configuration
        config = system.load_input_config(input_dir)
        
        logger.info(f"👤 Persona: {config['persona'][:100]}...")
        logger.info(f"🎯 Job: {config['job_to_be_done'][:100]}...")
        logger.info(f"🏷️ Type: {config.get('persona_type', 'unknown')} | Domain: {config.get('domain_focus', 'general')}")
        
        # ELITE processing
        result = system.process_documents(pdf_files, config)
        
        # Save with atomic write
        output_file = output_dir / "challenge1b_output.json"
        temp_file = output_dir / "challenge1b_output.json.tmp"
        
        with open(temp_file, 'w', encoding='utf-8') as f:
            json.dump(result, f, indent=2, ensure_ascii=False)
        
        temp_file.rename(output_file)
        
        total_time = time.time() - start_time
        
        logger.info("🏆 ELITE PROCESSING COMPLETED! 🏆")
        logger.info(f"⚡ Total processing time: {total_time:.2f}s")
        logger.info(f"📊 Extracted {len(result['extracted_sections'])} sections")
        logger.info(f"🎨 Generated {len(result['subsection_analysis'])} subsections")
        logger.info(f"📈 Average relevance score: {result['metadata'].get('avg_relevance_score', 0):.4f}")
        
    except Exception as e:
        logger.error(f"💥 FATAL ERROR: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()