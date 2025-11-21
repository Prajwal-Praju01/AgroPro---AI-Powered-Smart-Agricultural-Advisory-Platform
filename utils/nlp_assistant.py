"""
Smart Crop Assistant - NLP-based Q&A system for farmers
Provides intelligent answers to agricultural queries using rule-based NLP
"""

import re
from typing import Dict, List, Tuple

class CropAssistant:
    """
    Intelligent agricultural assistant using NLP for farmer queries
    No external API required - works offline with rule-based matching
    """
    
    def __init__(self):
        self.knowledge_base = self._build_knowledge_base()
        
    def _build_knowledge_base(self) -> Dict:
        """Build agricultural knowledge base with patterns and responses"""
        return {
            # Crop Recommendation Queries
            "crop_recommendation": {
                "patterns": [
                    r"(which|what) crop.*\b(grow|plant|cultivate|recommend)",
                    r"best crop for.*",
                    r"suggest.*crop",
                    r"(good|suitable) crop.*",
                ],
                "responses": {
                    "default": """Based on your soil conditions, I recommend:
                    
📋 Use our **Crop Recommendation** tool for personalized suggestions.
You'll need:
- Soil NPK values (Nitrogen, Phosphorus, Potassium)
- pH level
- Temperature & Humidity
- Rainfall data

**Quick Tips:**
- Rice: High N (>80), good rainfall (>150mm)
- Wheat: Moderate N (60-80), low rainfall (<100mm)  
- Cotton: High K (>40), warm climate
- Maize: High P (>40), moderate conditions""",
                    
                    "high_rainfall": """For **high rainfall areas** (>200mm):
- Rice ✓ (N: 80-120, pH: 5.5-7.0)
- Sugarcane ✓ (N: 100-150, warm climate)
- Banana ✓ (K: 40-80)""",
                    
                    "low_rainfall": """For **low rainfall areas** (<100mm):
- Wheat ✓ (N: 60-80, pH: 6.0-7.5)
- Bajra/Millet ✓ (drought resistant)
- Groundnut ✓ (moderate NPK)"""
                }
            },
            
            # Fertilizer Queries
            "fertilizer": {
                "patterns": [
                    r"fertilizer.*\b(use|apply|need|recommend)",
                    r"which fertilizer",
                    r"npk.*\b(ratio|value)",
                    r"(yellow|brown|pale).*leaves.*fertilizer",
                ],
                "responses": {
                    "default": """🌱 **Fertilizer Recommendations:**

Use our **Fertilizer Prediction** tool for precise suggestions based on:
- Soil type (Sandy, Loamy, Black, Red, Clayey)
- Current NPK levels
- Crop type

**Common Issues:**
- Yellow leaves → Need Nitrogen (use Urea 46-0-0)
- Purple leaves → Need Phosphorus (use DAP 18-46-0)
- Brown edges → Need Potassium (use MOP 0-0-60)
- Stunted growth → Balanced NPK (use 17-17-17)""",
                    
                    "nitrogen": """**Nitrogen Deficiency** (yellow leaves):
- Fertilizer: Urea (46-0-0) or Ammonium Sulfate
- Dosage: 100-150 kg/acre for cereals
- When: Before flowering stage
- Quick fix: Foliar spray with liquid urea""",
                    
                    "phosphorus": """**Phosphorus Deficiency** (purple leaves):
- Fertilizer: DAP (18-46-0) or SSP (0-16-0)
- Dosage: 50-75 kg/acre
- When: During planting
- Note: Works best in pH 6.0-7.5""",
                    
                    "potassium": """**Potassium Deficiency** (brown edges):
- Fertilizer: MOP (0-0-60) or SOP (0-0-50)
- Dosage: 40-60 kg/acre
- When: Flowering and fruiting stage
- Benefit: Improves disease resistance"""
                }
            },
            
            # Disease Queries
            "disease": {
                "patterns": [
                    r"disease.*\b(leaf|leaves|plant|crop)",
                    r"(yellow|brown|black|white).*\b(spot|patch|mark)",
                    r"(wilting|dying|rotting)",
                    r"fungus|pest|insect",
                ],
                "responses": {
                    "default": """🔍 **Disease Identification:**

Use our **Disease Detection** tool - upload a leaf image for accurate diagnosis.

**Common Diseases:**
- Yellow spots → Early/Late Blight
- White powder → Powdery Mildew  
- Brown patches → Bacterial Blight
- Wilting → Root rot or water stress

**Prevention:**
✓ Crop rotation
✓ Proper spacing
✓ Avoid overwatering
✓ Remove infected leaves""",
                    
                    "yellow_spots": """**Yellow Spots on Leaves:**
Possible causes:
1. Early Blight (fungal)
2. Nutrient deficiency (Nitrogen/Iron)
3. Viral infection

**Treatment:**
- Remove infected leaves
- Spray copper fungicide
- Improve drainage
- Apply balanced NPK fertilizer""",
                    
                    "white_powder": """**White Powdery Substance:**
Diagnosis: Powdery Mildew (fungal disease)

**Treatment:**
- Spray sulfur-based fungicide
- Improve air circulation
- Avoid overhead watering
- Apply in early morning

**Organic solution:** Neem oil spray"""
                }
            },
            
            # Weather Queries
            "weather": {
                "patterns": [
                    r"weather.*\b(today|tomorrow|forecast)",
                    r"(rain|rainfall|temperature)",
                    r"climate|monsoon",
                ],
                "responses": {
                    "default": """☀️ **Weather Information:**

Check our **Weather** section for:
- 5-day forecast
- Rainfall predictions
- Temperature trends
- Humidity levels

**Farming tips:**
- Avoid spraying before rain (within 6 hours)
- Irrigate in early morning or evening
- Harvest before heavy rain predictions"""
                }
            },
            
            # Price/Market Queries
            "price": {
                "patterns": [
                    r"price.*\b(crop|market)",
                    r"sell.*\b(crop|harvest)",
                    r"market rate",
                ],
                "responses": {
                    "default": """💰 **Crop Price Information:**

Use our **Price Prediction** tool for market rates.

**Market Tips:**
- Check MSP (Minimum Support Price) from government
- Compare prices across mandis
- Consider storage costs
- Sell during demand peaks

**Top Crops (Karnataka):**
- Rice: ₹2,000-2,500/quintal
- Wheat: ₹2,000-2,200/quintal
- Cotton: ₹5,500-6,000/quintal"""
                }
            },
            
            # Yield Queries
            "yield": {
                "patterns": [
                    r"yield.*\b(increase|improve|boost)",
                    r"production.*\b(low|poor)",
                    r"harvest.*\b(less|small)",
                ],
                "responses": {
                    "default": """📈 **Improve Crop Yield:**

Use our **Yield Prediction** tool to estimate production.

**Yield Boosting Tips:**
1. Soil Testing → Correct NPK application
2. Quality Seeds → Certified varieties
3. Proper Spacing → Avoid overcrowding
4. Timely Irrigation → Critical stages
5. Pest Management → Regular monitoring
6. Micronutrients → Zinc, Boron application"""
                }
            },
            
            # General Farming
            "general": {
                "patterns": [
                    r"how to.*\b(farm|grow)",
                    r"(help|guide|advice)",
                    r"what is",
                ],
                "responses": {
                    "default": """🌾 **AgroPro Platform Features:**

I can help you with:

1. **Crop Recommendation** - Best crop for your soil
2. **Fertilizer Advice** - NPK recommendations  
3. **Disease Detection** - Identify plant diseases
4. **Price Prediction** - Market rates forecast
5. **Yield Estimation** - Expected production
6. **Weather Info** - 5-day forecast

**Ask me:**
- "Which crop should I grow?"
- "Which fertilizer for yellow leaves?"
- "What disease does my plant have?"
- "What's the market price for rice?"

Type your question in plain language!"""
                }
            }
        }
    
    def _extract_context(self, query: str) -> Dict[str, bool]:
        """Extract context clues from query"""
        query_lower = query.lower()
        return {
            "high_rainfall": any(word in query_lower for word in ["rain", "monsoon", "wet", "flood"]),
            "low_rainfall": any(word in query_lower for word in ["dry", "drought", "arid", "less rain"]),
            "yellow": "yellow" in query_lower,
            "brown": "brown" in query_lower,
            "white": "white" in query_lower,
            "nitrogen": any(word in query_lower for word in ["nitrogen", "n ", " n"]),
            "phosphorus": any(word in query_lower for word in ["phosphorus", "p ", " p"]),
            "potassium": any(word in query_lower for word in ["potassium", "k ", " k"]),
            "spots": any(word in query_lower for word in ["spot", "patch", "mark"]),
            "powder": any(word in query_lower for word in ["powder", "dust", "white coating"]),
        }
    
    def _match_category(self, query: str) -> Tuple[str, float]:
        """Match query to knowledge category"""
        query_lower = query.lower()
        best_match = ("general", 0.0)
        
        for category, data in self.knowledge_base.items():
            for pattern in data["patterns"]:
                if re.search(pattern, query_lower, re.IGNORECASE):
                    # Calculate confidence based on pattern specificity
                    confidence = 0.8 + (len(pattern) / 1000)
                    if confidence > best_match[1]:
                        best_match = (category, confidence)
        
        return best_match
    
    def _select_response(self, category: str, context: Dict[str, bool]) -> str:
        """Select appropriate response based on context"""
        responses = self.knowledge_base[category]["responses"]
        
        # Context-based response selection
        if category == "crop_recommendation":
            if context["high_rainfall"]:
                return responses.get("high_rainfall", responses["default"])
            elif context["low_rainfall"]:
                return responses.get("low_rainfall", responses["default"])
        
        elif category == "fertilizer":
            if context["nitrogen"] or context["yellow"]:
                return responses.get("nitrogen", responses["default"])
            elif context["phosphorus"]:
                return responses.get("phosphorus", responses["default"])
            elif context["potassium"] or context["brown"]:
                return responses.get("potassium", responses["default"])
        
        elif category == "disease":
            if context["yellow"] and context["spots"]:
                return responses.get("yellow_spots", responses["default"])
            elif context["white"] or context["powder"]:
                return responses.get("white_powder", responses["default"])
        
        return responses["default"]
    
    def ask(self, query: str) -> Dict[str, any]:
        """
        Process farmer's question and return intelligent response
        
        Args:
            query: Natural language question from farmer
            
        Returns:
            Dict with response, category, and confidence
        """
        if not query or len(query.strip()) < 3:
            return {
                "response": "Please ask a complete question about crops, diseases, fertilizers, or farming.",
                "category": "error",
                "confidence": 0.0
            }
        
        # Extract context and match category
        context = self._extract_context(query)
        category, confidence = self._match_category(query)
        
        # Select appropriate response
        response = self._select_response(category, context)
        
        return {
            "response": response,
            "category": category,
            "confidence": confidence,
            "query": query
        }
    
    def get_quick_answers(self) -> List[Dict[str, str]]:
        """Get list of quick answer suggestions"""
        return [
            {"question": "Which crop should I grow?", "category": "crop_recommendation"},
            {"question": "Which fertilizer for yellow leaves?", "category": "fertilizer"},
            {"question": "How to identify plant diseases?", "category": "disease"},
            {"question": "What's the market price?", "category": "price"},
            {"question": "How to increase yield?", "category": "yield"},
            {"question": "What features does this platform have?", "category": "general"},
        ]


# Create global instance
assistant = CropAssistant()


def get_answer(query: str) -> Dict[str, any]:
    """Convenience function to get answer"""
    return assistant.ask(query)
