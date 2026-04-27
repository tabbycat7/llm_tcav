"""Dataset definitions for the signaling-game TCAV experiment.

Positive examples: business scenarios whose core dynamic is
    information asymmetry + costly/credible signaling.
Negative examples: general business scenarios with NO signaling dynamic
    (operations, logistics, budgeting, etc.)  that share similar surface
    form (English business text of comparable length).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class ConceptDataset:
    positive: list[str] = field(default_factory=list)
    negative: list[str] = field(default_factory=list)


@dataclass
class TestSample:
    text: str
    label: int          # 1 = positive (signaling game), 0 = negative


def get_signaling_game_dataset() -> ConceptDataset:
    """Return the training split for the 'signaling game' concept."""

    positive = [
        # --- Costly signaling / credible commitment ---
        "A startup founder pledges her personal home as collateral during a financing round to show investors that she truly believes in the venture. How should investors interpret this behavior?",
        "A luxury brand keeps its prices far above production cost and rents expensive flagship stores in prestigious shopping districts. What is the business logic behind this high-cost operating strategy?",
        "A job candidate has a Harvard MBA, even though the role does not directly require MBA coursework. Why might employers still treat the degree as valuable information?",
        "A used-car dealer voluntarily offers a two-year quality warranty in a market where buyers cannot easily verify vehicle condition. What is the deeper strategic purpose of this offer?",
        "A newly public technology company chooses an IPO price below what analysts believe the market would bear. Analysts say the low price communicates confidence in long-term growth.",
        "A consumer brand spends millions of dollars on a 30-second Super Bowl advertisement. What information might such an unusually expensive advertising campaign convey to consumers?",
        "In a business negotiation, one party deliberately reveals that it has strong outside options and shows evidence of active talks with rival partners. How could this affect the bargaining outcome?",
        "Before environmental standards become mandatory, a firm spends heavily on green production facilities and obtains third-party certification. How can this improve its market reputation?",
        "A consulting firm charges fees far above the industry average and refuses to take small projects. How can this pricing policy communicate information about the firm's capability?",
        "Before a major product launch, a technology CEO buys a large amount of company stock and publicly discloses the transaction. How should the market interpret this action?",
        # --- Bid / tender signaling ---
        "During a tender process, a construction company submits an unusually detailed technical proposal that far exceeds the formal requirements. What is the purpose of this extra effort?",
        "A restaurant designs an open kitchen so customers can directly observe the entire food preparation process. What advantage does this transparency create in a market with quality uncertainty?",
        "Before taking a case, a lawyer offers a no-win, no-fee contract. How does this risk-sharing arrangement affect the client's assessment of the lawyer's ability?",
        "An automobile brand offers a ten-year or one-million-mile warranty, far beyond the common three-year warranty. What market effect does this promise create?",
        "During a venture capital pitch, a startup emphasizes that several team members left high-paying jobs at established technology companies to join the venture. Why is this information important to investors?",
        # --- Information disclosure as signal ---
        "On an e-commerce platform, a seller voluntarily displays real negative reviews and return-rate data instead of showing only positive feedback. How can this disclosure strategy affect consumer trust?",
        "When lending to a small business, a bank requires the owner to provide a personal guarantee. Analyze the logic of this requirement from an information-economics perspective.",
        "A software company offers a six-month free trial for its enterprise product, much longer than the 30-day trial offered by competitors. What signal does this send to potential buyers?",
        "A high-end watch brand insists on hand-finishing components even though machine finishing is more precise and cheaper. What commercial value can this apparently inefficient production method create?",
        "In an acquisition negotiation, the buyer offers a 20 percent premium above market value and promises to retain the target's entire management team. What information do these terms convey?",
        # --- Market signaling / reputation ---
        "A technology company invests heavily in research and development before its product is profitable, and publicly shares a detailed technical roadmap with investors. How can this affect the market's view of its prospects?",
        "At an early stage, an entrepreneur rejects investment offers from several famous venture capital firms and accepts only strategic investors with specific industry expertise. What is the deeper logic of this selective fundraising strategy?",
        "An insurer introduces usage-based car insurance where low-mileage drivers receive large discounts. How can this pricing scheme help separate low-risk and high-risk customers?",
        "In the academic job market, candidates list citation counts and journal impact factors on their CVs. What role do these quantitative indicators play when hiring committees face information asymmetry?",
        "An e-commerce platform launches a policy that compensates buyers ten times the purchase price if a product is counterfeit, far above the legal minimum. What competitive advantage does this self-imposed penalty create?",
        "A pharmaceutical company publicly releases all clinical-trial data during development, including failed trials. How can this unusual transparency affect industry reputation and investor confidence?",
        "A property developer invites an independent third party to supervise construction quality from the earliest project stages and publishes the reports in the sales office. What strategic value does this have when buyer confidence is weak?",
        "A job candidate voluntarily discusses a failed past project during an interview and explains what they learned from it. Under what conditions can this apparent weakness improve the employer's assessment?",
        "A hotel chain allows customers to cancel on the day of arrival for any reason and receive a full refund. What does this generous cancellation policy communicate about service quality?",
        "The founding team of a blockchain company locks its tokens for five years instead of the industry-standard one year. How might investors interpret this unusually long lock-up commitment?",
    ]

    negative = [
        # --- Operations / logistics ---
        "A manufacturing company is evaluating whether to move its production line from an expensive coastal region to a lower-cost inland region. Analyze the operational advantages and disadvantages of the relocation.",
        "A retail chain needs to redesign its national warehouse network so that delivery time falls from 48 hours to 24 hours. How should the logistics plan be structured?",
        "An e-commerce platform's user retention rate has declined for six consecutive months. Analyze the possible causes and propose product-level improvements.",
        "A company must choose between upgrading its ERP system and building a new data platform. Compare the expected return on investment of the two technical options.",
        "A fast-moving consumer goods company is considering expansion into smaller regional cities. Evaluate market size, channel strategy, and sales-team requirements.",
        "A factory's production yield has fallen from 98 percent to 92 percent. Analyze likely causes and propose a quality-improvement plan.",
        # --- Technology / architecture ---
        "A software company must decide whether its next-generation product should use a cloud-native architecture or continue with a traditional deployment model. Analyze the two technical choices.",
        "An internet company's server costs increased by 200 percent over the past year. Analyze the reasons for the cost growth and propose technical optimization measures.",
        "A supermarket chain is evaluating the feasibility of introducing self-checkout systems. Analyze the decision from the perspectives of return on investment and implementation risk.",
        "A technology company is considering building an overseas research center to access local talent. Analyze the feasibility and management challenges.",
        # --- Budgeting / finance / planning ---
        "A company is preparing its annual budget and must allocate limited resources between research and development and marketing. Provide a decision framework for the allocation.",
        "A logistics company needs to plan next year's fleet renewal and choose between purchasing new trucks and leasing vehicles. Conduct a cost-benefit analysis.",
        "A manufacturing firm needs to set safety-stock levels for components in order to balance inventory holding costs against stockout risk.",
        "A commercial bank is optimizing its loan-approval process and wants to reduce approval time from five business days to one business day. Design a process-improvement plan.",
        "A power company needs to plan generation capacity for the next decade and decide the mix of coal, wind, and solar assets.",
        # --- Agriculture / energy / industry ---
        "An agricultural business is evaluating the cost and expected output gains from installing an intelligent irrigation system. Conduct an investment-return analysis.",
        "An airline needs to optimize its route network and decide whether to add flights on existing popular routes or open new routes.",
        "A real-estate company is analyzing land-bank strategy across different cities and must allocate investment between large metropolitan areas and smaller regional markets.",
        "A restaurant chain plans to expand from major cities into second-tier cities and needs to design store-site selection and standardized operations.",
        "A factory must decide whether to purchase new automation equipment or upgrade existing machines. Conduct a full lifecycle cost analysis.",
        # --- Digital / platform / retail ---
        "A retailer is evaluating whether to replace its points-based loyalty program with a paid membership program. Analyze the impact on revenue and customer stickiness.",
        "A manufacturer's supply chain is affected by raw-material price volatility and needs a strategy combining futures hedging and multi-source procurement.",
        "An online education company must decide whether to produce course content internally or partner with third-party content providers. Compare the two models.",
        "A city bus system needs to optimize route layout to improve coverage and operating efficiency. Propose a plan based on passenger-flow data.",
        "An electric-vehicle company is selecting a battery supplier and must balance cost, energy density, and supply reliability.",
        "A pharmacy chain is evaluating whether to add online medical consultations and medicine-delivery services. Analyze market demand and regulatory risk.",
        "A steel company needs to plan a pathway for meeting carbon-emission targets and choose between production-process upgrades and purchasing carbon credits.",
        "An internet company is optimizing its recommendation algorithm to increase daily active users and average session duration on a content platform.",
        "A property-management company needs to evaluate the long-term return and implementation path for introducing an intelligent building-management system.",
        "A food-processing company is evaluating whether to build a cold-chain logistics center and where the optimal location should be.",
    ]

    return ConceptDataset(positive=positive, negative=negative)


def get_test_dataset() -> list[TestSample]:
    """Return held-out test samples (not used for probe training)."""
    return [
        # --- Positive (signaling game) ---
        TestSample(
            "During an angel round, a startup founder invests all of her personal savings into the company and signs a strict performance-based agreement. How should investors interpret this behavior?",
            label=1,
        ),
        TestSample(
            "A newly formed law firm rents a luxurious office in the city's most expensive business district even though current revenue barely covers the rent. What logic could explain this apparently irrational choice?",
            label=1,
        ),
        TestSample(
            "An electronics manufacturer prints twelve international quality-certification marks on its packaging. What role do these certifications play when consumers cannot easily distinguish product quality?",
            label=1,
        ),
        TestSample(
            "In venture capital, general partners usually invest their own money in the fund alongside limited partners. Why is this arrangement considered important?",
            label=1,
        ),
        TestSample(
            "A furniture brand announces lifetime free repairs for all products, including damage caused by customers themselves. How does this unusually strong after-sales promise affect pre-purchase quality judgments?",
            label=1,
        ),
        TestSample(
            "At a product launch, a startup invites an independent testing agency to demonstrate the test process live instead of simply showing its own prepared report. What is the strategic meaning of this choice?",
            label=1,
        ),
        # --- Negative (no signaling) ---
        TestSample(
            "A courier company needs to balance operating cost and customer satisfaction when choosing between next-day delivery and same-day delivery service standards. Analyze the two options.",
            label=0,
        ),
        TestSample(
            "A large shopping mall is redesigning its tenant mix across floors to maximize annual revenue per square meter. Propose an optimization plan.",
            label=0,
        ),
        TestSample(
            "A manufacturing firm is evaluating whether to adopt lean manufacturing methods to reduce waste in production and improve efficiency.",
            label=0,
        ),
        TestSample(
            "A telecom operator needs to balance dense 5G base-station deployment with cost control. Analyze deployment strategies for different city types.",
            label=0,
        ),
        TestSample(
            "A convenience-store chain is considering converting some locations to 24-hour operation. Analyze the decision from labor-cost and incremental-revenue perspectives.",
            label=0,
        ),
        TestSample(
            "A manufacturing company must decide whether to upgrade quality inspection from manual sampling to a full AI-vision inspection system. Evaluate technical feasibility and return on investment.",
            label=0,
        ),
    ]


def _default_dataset_payload() -> dict:
    train = get_signaling_game_dataset()
    test = get_test_dataset()
    return {
        "name": "signaling_game_business_en",
        "description": "Default TCAV dataset for signaling-game concept probing.",
        "train": {
            "positive": train.positive,
            "negative": train.negative,
        },
        "test": [
            {"text": sample.text, "label": sample.label}
            for sample in test
        ],
    }


def save_dataset_json(
    path: str | Path,
    train: ConceptDataset | None = None,
    test: list[TestSample] | None = None,
    *,
    name: str = "custom_tcav_dataset",
    description: str = "",
) -> Path:
    """Save train/test dataset to JSON."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    if train is None and test is None:
        payload = _default_dataset_payload()
    else:
        if train is None:
            raise ValueError("train must be provided when test is provided.")
        payload = {
            "name": name,
            "description": description,
            "train": {
                "positive": train.positive,
                "negative": train.negative,
            },
            "test": [
                {"text": sample.text, "label": int(sample.label)}
                for sample in (test or [])
            ],
        }

    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def load_dataset_json(path: str | Path) -> tuple[ConceptDataset, list[TestSample]]:
    """Load train/test dataset from JSON.

    Supported schemas:
    1) {"train": {"positive": [...], "negative": [...]}, "test": [...]}
    2) {"positive": [...], "negative": [...], "test": [...]}  (legacy)
    """
    path = Path(path)
    payload = json.loads(path.read_text(encoding="utf-8"))

    train_payload = payload.get("train", payload)
    positive = train_payload.get("positive")
    negative = train_payload.get("negative")
    if not isinstance(positive, list) or not isinstance(negative, list):
        raise ValueError("Dataset JSON must contain train.positive/train.negative lists.")
    if not all(isinstance(x, str) for x in positive + negative):
        raise ValueError("All train positive/negative samples must be strings.")

    test_samples: list[TestSample] = []
    for item in payload.get("test", []):
        if isinstance(item, str):
            raise ValueError("Test items must be objects with text/question and label.")
        if not isinstance(item, dict):
            raise ValueError("Each test item must be a JSON object.")
        text = item.get("text", item.get("question"))
        label = item.get("label")
        if not isinstance(text, str):
            raise ValueError("Each test item must contain a string field: text or question.")
        if label not in (0, 1):
            raise ValueError("Each test item label must be 0 or 1.")
        test_samples.append(TestSample(text=text, label=int(label)))

    return ConceptDataset(positive=positive, negative=negative), test_samples


def load_dataset_for_pipeline(dataset_json: str | Path | None) -> tuple[ConceptDataset, list[TestSample], str]:
    """Load dataset for run_tcav pipeline.

    If `dataset_json` exists, load from it.
    If it does not exist, create a default JSON file at that path and load it.
    If `dataset_json` is None, use in-code default dataset.
    """
    if dataset_json is None:
        return get_signaling_game_dataset(), get_test_dataset(), "built-in default dataset"

    dataset_path = Path(dataset_json).expanduser().resolve()
    if not dataset_path.exists():
        save_dataset_json(dataset_path)
        print(
            f"[dataset] WARNING: file did not exist; wrote DEFAULT dataset (30+30 train, 12 test) to:\n"
            f"          {dataset_path}\n"
            "          If you meant a different file, check the path (e.g. `data/...` vs `.data/...`).",
        )
    train, test = load_dataset_json(dataset_path)
    return train, test, str(dataset_path)
