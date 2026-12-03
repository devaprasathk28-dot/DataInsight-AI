"""
Phase 19: Domain Intelligence Analyzer.
Categorizes natural-language problem descriptions into 20+ specific domains with
subdomain granularity, confidence estimation, and evidence span tracking.
"""

import re
from typing import Tuple, Optional, List
from src.ml.problem_intelligence.problem_schema import (
    SUPPORTED_DOMAINS, EvidenceSpan, EvidenceLevel
)


DOMAIN_KEYWORDS = {
    "Finance": {
        "keywords": [
            r"\bfraud\b", r"\btransaction(s)?\b", r"\bcredit\b", r"\bloan(s)?\b",
            r"\bstock(s)?\b", r"\bbank(ing)?\b", r"\binvestment(s)?\b", r"\btrading\b",
            r"\bportfolio\b", r"\bmortgage\b", r"\bdefault\b", r"\bfinancial\b",
            r"\binterest rate\b", r"\bcapital\b", r"\bliquidity\b"
        ],
        "subdomains": {
            "Fraud Detection": [r"\bfraud\b", r"\bunusual transaction\b", r"\banti-money laundering\b"],
            "Credit Risk": [r"\bcredit\b", r"\bloan\b", r"\bdefault\b", r"\bborrower\b"],
            "Asset Pricing": [r"\bstock\b", r"\btrading\b", r"\bportfolio\b", r"\basset\b"]
        }
    },
    "Healthcare": {
        "keywords": [
            r"\bpatient(s)?\b", r"\bclinical\b", r"\bdisease(s)?\b", r"\bdiagnos(is|e|tic)\b",
            r"\bmedical\b", r"\bhospital(s)?\b", r"\bsymptom(s)?\b", r"\bdoctor(s)?\b",
            r"\bcancer\b", r"\btreatment(s)?\b", r"\bdrug(s)?\b", r"\bx-ray(s)?\b",
            r"\bmri\b", r"\bpathology\b", r"\bvital sign(s)?\b", r"\bhealth\b"
        ],
        "subdomains": {
            "Medical Diagnosis": [r"\bdiagnos", r"\bdisease\b", r"\bcancer\b", r"\bx-ray\b"],
            "Patient Management": [r"\bpatient\b", r"\bhospital\b", r"\breadmission\b"],
            "Pharmacology": [r"\bdrug\b", r"\bmedication\b", r"\btreatment\b"]
        }
    },
    "Telecommunications": {
        "keywords": [
            r"\btelecom(s)?\b", r"\btelecommunication(s)?\b", r"\bsubscriber(s)?\b",
            r"\bchurn\b", r"\bcell tower(s)?\b", r"\bbandwidth\b", r"\bcall drop(s)?\b",
            r"\bdata plan(s)?\b", r"\bmobile network\b", r"\bsubscription\b", r"\bbilling history\b"
        ],
        "subdomains": {
            "Customer Churn": [r"\bchurn\b", r"\bleave the company\b", r"\bcancel.*subscription\b"],
            "Network Optimization": [r"\bcell tower\b", r"\bcall drop\b", r"\bbandwidth\b"]
        }
    },
    "Transportation": {
        "keywords": [
            r"\btraffic\b", r"\bcongestion\b", r"\bvehicle(s)?\b", r"\btransit\b",
            r"\bfleet\b", r"\brouting\b", r"\bintersection(s)?\b", r"\bjunction(s)?\b",
            r"\broad(s)?\b", r"\bhighway\b", r"\btrain(s)?\b", r"\bbus(es)?\b",
            r"\btraffic signal(s)?\b", r"\btraffic light(s)?\b", r"\bcommute\b"
        ],
        "subdomains": {
            "Traffic Management": [r"\btraffic\b", r"\bcongestion\b", r"\bsignal\b", r"\bjunction\b"],
            "Fleet & Logistics": [r"\bfleet\b", r"\brouting\b", r"\btransit\b"]
        }
    },
    "Energy": {
        "keywords": [
            r"\belectricity\b", r"\bpower\b", r"\bgrid\b", r"\bsolar\b",
            r"\bwind energy\b", r"\bbattery\b", r"\brenewable\b", r"\bload forecast(ing)?\b",
            r"\benergy consumption\b", r"\bkilowatt\b", r"\bmw\b", r"\bgenerator\b"
        ],
        "subdomains": {
            "Load Forecasting": [r"\bload\b", r"\bconsumption\b", r"\belectricity\b"],
            "Renewable Generation": [r"\bsolar\b", r"\bwind\b", r"\brenewable\b"]
        }
    },
    "Real Estate": {
        "keywords": [
            r"\bhouse price(s)?\b", r"\bhousing\b", r"\bproperty\b", r"\breal estate\b",
            r"\bapartment(s)?\b", r"\bmortgage\b", r"\bbedroom(s)?\b", r"\bsquare feet\b",
            r"\bsqft\b", r"\btenant(s)?\b", r"\blandlord\b"
        ],
        "subdomains": {
            "Valuation": [r"\bprice\b", r"\bvaluation\b", r"\bvalue\b"],
            "Rental Market": [r"\btenant\b", r"\brent\b", r"\blease\b"]
        }
    },
    "Manufacturing": {
        "keywords": [
            r"\bfactory\b", r"\bassembly line\b", r"\bequipment failure\b",
            r"\bpredictive maintenance\b", r"\bquality control\b", r"\bdefect(s)?\b",
            r"\btool wear\b", r"\bmachinery\b", r"\bindustrial\b", r"\bvibration\b"
        ],
        "subdomains": {
            "Predictive Maintenance": [r"\bmaintenance\b", r"\bfailure\b", r"\btool wear\b"],
            "Defect Detection": [r"\bdefect\b", r"\bquality\b", r"\bassembly\b"]
        }
    },
    "Cybersecurity": {
        "keywords": [
            r"\bmalware\b", r"\bintrusion\b", r"\bfirewall\b", r"\bddos\b",
            r"\bphishing\b", r"\bbreach\b", r"\bcyber attack(s)?\b", r"\bpayload\b",
            r"\bvulnerability\b", r"\bsecurity threat(s)?\b"
        ],
        "subdomains": {
            "Intrusion Detection": [r"\bintrusion\b", r"\battack\b", r"\bddos\b"],
            "Malware Analysis": [r"\bmalware\b", r"\bpayload\b", r"\bvirus\b"]
        }
    },
    "E-commerce": {
        "keywords": [
            r"\be-commerce\b", r"\bonline store\b", r"\bcart abandonment\b",
            r"\bproduct recommendation(s)?\b", r"\bmarketplace\b", r"\bproduct review(s)?\b",
            r"\badd to cart\b", r"\bcheckout\b"
        ],
        "subdomains": {
            "Recommendations": [r"\brecommendation\b", r"\bsuggestion\b"],
            "Conversion Optimization": [r"\bcart\b", r"\bcheckout\b", r"\babandonment\b"]
        }
    },
    "Agriculture": {
        "keywords": [
            r"\bcrop(s)?\b", r"\bsoil\b", r"\bharvest\b", r"\byield\b",
            r"\bfarm(ing|er)?\b", r"\birrigation\b", r"\bfertilizer\b", r"\bpest(s)?\b",
            r"\bwheat\b", r"\brice\b"
        ],
        "subdomains": {
            "Yield Prediction": [r"\byield\b", r"\bharvest\b"],
            "Agronomy": [r"\bsoil\b", r"\birrigation\b", r"\bpest\b"]
        }
    },
    "Education": {
        "keywords": [
            r"\bstudent(s)?\b", r"\bcourse(s)?\b", r"\bgrade(s)?\b", r"\bdropout\b",
            r"\bexam(s)?\b", r"\bschool(s)?\b", r"\bacademic\b", r"\buniversity\b"
        ],
        "subdomains": {
            "Student Performance": [r"\bgrade\b", r"\bexam\b", r"\bdropout\b"]
        }
    },
    "Retail": {
        "keywords": [
            r"\bretail\b", r"\bstore sales\b", r"\binventory\b", r"\bmerchandise\b",
            r"\bpoint of sale\b", r"\bshelf\b"
        ],
        "subdomains": {
            "Inventory & Sales": [r"\binventory\b", r"\bsales\b"]
        }
    },
    "Supply Chain": {
        "keywords": [
            r"\bsupply chain\b", r"\blogistics\b", r"\bwarehouse\b", r"\bshipment(s)?\b",
            r"\bfreight\b", r"\bdelivery delay\b", r"\bsupplier\b"
        ],
        "subdomains": {
            "Logistics": [r"\bshipment\b", r"\bdelay\b", r"\bwarehouse\b"]
        }
    },
    "Climate": {
        "keywords": [
            r"\bclimate\b", r"\brainfall\b", r"\bweather forecast(ing)?\b",
            r"\bprecipitation\b", r"\bdrought\b", r"\bhurricane\b", r"\bflood\b"
        ],
        "subdomains": {
            "Weather Forecasting": [r"\brainfall\b", r"\bweather\b", r"\bprecipitation\b"]
        }
    },
    "Environment": {
        "keywords": [
            r"\benvironment(al)?\b", r"\bpollution\b", r"\bair quality\b", r"\baqi\b",
            r"\bcarbon emission(s)?\b", r"\bdeforestation\b", r"\bwater quality\b"
        ],
        "subdomains": {
            "Air & Water Quality": [r"\bair quality\b", r"\baqi\b", r"\bpollution\b"]
        }
    },
    "Marketing": {
        "keywords": [
            r"\bmarketing campaign\b", r"\bad click(s)?\b", r"\bctr\b",
            r"\blead generation\b", r"\bcustomer acquisition\b", r"\badvertising\b"
        ],
        "subdomains": {
            "Campaign Optimization": [r"\bcampaign\b", r"\bad click\b", r"\blead\b"]
        }
    },
    "Sports": {
        "keywords": [
            r"\bsport(s)?\b", r"\bplayer performance\b", r"\bmatch outcome\b",
            r"\bgame score\b", r"\bathletic\b", r"\bfootball\b", r"\bbasketball\b"
        ],
        "subdomains": {
            "Performance Analysis": [r"\bplayer\b", r"\bmatch\b", r"\bgame\b"]
        }
    },
    "Social Media": {
        "keywords": [
            r"\bsocial media\b", r"\btweet(s)?\b", r"\buser post(s)?\b",
            r"\bhashtag(s)?\b", r"\bvirality\b", r"\bfollower(s)?\b"
        ],
        "subdomains": {
            "Content Analysis": [r"\btweet\b", r"\bpost\b", r"\bvirality\b"]
        }
    },
    "Government": {
        "keywords": [
            r"\bgovernment\b", r"\bpublic policy\b", r"\bcensus\b", r"\btaxation\b",
            r"\belection(s)?\b", r"\bmunicipal\b"
        ],
        "subdomains": {
            "Public Analytics": [r"\bpolicy\b", r"\bcensus\b", r"\belection\b"]
        }
    },
    "Industrial IoT": {
        "keywords": [
            r"\bindustrial iot\b", r"\bscada\b", r"\bplc\b", r"\bindustrial sensor(s)?\b",
            r"\btelemetry\b", r"\bactuator(s)?\b"
        ],
        "subdomains": {
            "Sensor Monitoring": [r"\bsensor\b", r"\btelemetry\b", r"\bscada\b"]
        }
    }
}


class DomainAnalyzer:
    """Analyzes text to extract domain, subdomain, confidence, and evidence spans."""

    @classmethod
    def analyze(cls, text: str) -> Tuple[str, Optional[str], float, List[EvidenceSpan]]:
        low_text = text.lower()
        matched_scores = {}
        matched_evidence = {}
        matched_subdomains = {}

        for domain, conf in DOMAIN_KEYWORDS.items():
            score = 0
            ev_spans = []
            for pat in conf["keywords"]:
                for match in re.finditer(pat, low_text):
                    score += 1
                    # record match
                    ev_spans.append(
                        EvidenceSpan(
                            field="domain",
                            span_text=text[match.start():match.end()],
                            start_char=match.start(),
                            end_char=match.end(),
                            reasoning=f"Matched domain pattern '{pat}' for domain {domain}"
                        )
                    )
            if score > 0:
                matched_scores[domain] = score
                matched_evidence[domain] = ev_spans
                # check subdomains
                best_sub = None
                sub_score = 0
                for sub, sub_pats in conf.get("subdomains", {}).items():
                    curr_sub_score = 0
                    for spat in sub_pats:
                        if re.search(spat, low_text):
                            curr_sub_score += 1
                    if curr_sub_score > sub_score:
                        sub_score = curr_sub_score
                        best_sub = sub
                matched_subdomains[domain] = best_sub

        if not matched_scores:
            # Check for generic/unknown
            return "General / Unknown", None, 0.40, []

        # Find domain with highest count of evidence matches
        best_domain = max(matched_scores.keys(), key=lambda d: matched_scores[d])
        score = matched_scores[best_domain]
        confidence = min(0.95, 0.60 + score * 0.12)
        subdomain = matched_subdomains.get(best_domain)
        spans = matched_evidence.get(best_domain, [])

        return best_domain, subdomain, round(confidence, 2), spans
