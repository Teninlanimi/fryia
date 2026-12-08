"""Curated Stablecoin & Fintech SEO Intent and GSC Cannibalization dataset builders.

Design principles (honest-evaluation first):
1. Queries span 24 distinct entity/topic groups so GroupKFold(entity_group) tests
   generalization to unseen stablecoins, payment rails, and fintech brands.
2. Surface words like 'api', 'fees', 'stablecoin', 'settlement', 'wallet', and 'compliance'
   appear across multiple intents so neither rule baselines nor ML models get artificial 100% accuracy.
3. GSC cannibalization data spans 12 distinct simulated fintech/stablecoin sites with realistic
   benign multi-URL cases (sitelinks, distinct sub-intents) alongside true harmful collisions
   (split equity, intent-mismatch collisions, regional duplicates).
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from src.config import (
    FINTECH_GSC_PATH,
    FINTECH_INTENT_PATH,
    PROCESSED_DIR,
    RANDOM_SEED,
    SEO_TO_BRODER,
)

# Format: (query, seo_intent, sub_vertical, entity_group)
# Every entity_group has queries across multiple intents to prevent entity-to-label leakage.
CURATED_FINTECH_QUERIES: list[tuple[str, str, str, str]] = [
    # --- USDC / Circle ---
    ("what is usdc stablecoin", "informational", "stablecoins", "usdc"),
    ("how does usdc maintain its dollar peg", "informational", "stablecoins", "usdc"),
    ("usdc reserve breakdown monthly attestation", "informational", "stablecoins", "usdc"),
    ("is usdc safer than bank deposits", "informational", "stablecoins", "usdc"),
    ("usdc settlement finality time on base vs solana", "informational", "stablecoins", "usdc"),
    ("usdc vs usdt for b2b treasury", "commercial", "stablecoins", "usdc"),
    ("usdc vs pyusd enterprise fees", "commercial", "stablecoins", "usdc"),
    ("best chain for low fee usdc transfers", "commercial", "stablecoins", "usdc"),
    ("top institutional usdc custody providers", "commercial", "stablecoins", "usdc"),
    ("usdc vs swift wire cost comparison", "commercial", "cross_border_payments", "usdc"),
    ("buy usdc with ach zero fee", "transactional", "wallets_exchanges", "usdc"),
    ("convert usdc to usd bank account", "transactional", "wallets_exchanges", "usdc"),
    ("integrate usdc checkout api", "transactional", "fintech_infrastructure", "usdc"),
    ("mint usdc institutional onboarding", "transactional", "stablecoins", "usdc"),
    ("send usdc cross border supplier payment", "transactional", "cross_border_payments", "usdc"),
    ("circle usdc transparency page", "navigational", "stablecoins", "usdc"),
    ("circle developer docs usdc cctp", "navigational", "fintech_infrastructure", "usdc"),
    ("circle mint portal login", "navigational", "stablecoins", "usdc"),
    ("usdc smart contract address ethereum", "navigational", "stablecoins", "usdc"),
    ("usdc", "informational", "stablecoins", "usdc"),

    # --- USDT / Tether ---
    ("how tether usdt backing works", "informational", "stablecoins", "usdt"),
    ("usdt trc20 vs erc20 gas differences", "informational", "stablecoins", "usdt"),
    ("why does usdt trade above or below 1 dollar", "informational", "stablecoins", "usdt"),
    ("is usdt legal under eu mica rules", "informational", "compliance_regulation", "usdt"),
    ("usdt market share in emerging markets", "informational", "stablecoins", "usdt"),
    ("usdt vs dai decentralization tradeoff", "commercial", "stablecoins", "usdt"),
    ("cheapest network to send usdt", "commercial", "cross_border_payments", "usdt"),
    ("best business wallet for usdt payouts", "commercial", "wallets_exchanges", "usdt"),
    ("usdt vs eurc for vendor payments", "commercial", "cross_border_payments", "usdt"),
    ("usdt merchant payment gateway comparison", "commercial", "fintech_infrastructure", "usdt"),
    ("swap usdt to local currency nigeria", "transactional", "wallets_exchanges", "usdt"),
    ("accept usdt payments on ecommerce store", "transactional", "fintech_infrastructure", "usdt"),
    ("redeem usdt for fiat wire", "transactional", "wallets_exchanges", "usdt"),
    ("buy usdt with corporate debit card", "transactional", "wallets_exchanges", "usdt"),
    ("tether transparency reserves report", "navigational", "stablecoins", "usdt"),
    ("tether io account login", "navigational", "wallets_exchanges", "usdt"),
    ("usdt tronscan contract tracker", "navigational", "stablecoins", "usdt"),

    # --- EURC & Euro Stablecoins ---
    ("what is eurc euro stablecoin", "informational", "stablecoins", "eurc"),
    ("euro stablecoin adoption in sepa zone", "informational", "stablecoins", "eurc"),
    ("how euro backed stablecoins handle negative rates", "informational", "treasury_yield", "eurc"),
    ("eurc vs eurt liquidity comparison", "commercial", "stablecoins", "eurc"),
    ("best mica compliant euro stablecoins 2026", "commercial", "compliance_regulation", "eurc"),
    ("eurc vs sepa instant for fx settlement", "commercial", "cross_border_payments", "eurc"),
    ("convert eurc to usdc onchain", "transactional", "wallets_exchanges", "eurc"),
    ("settle european invoices in eurc", "transactional", "cross_border_payments", "eurc"),
    ("circle eurc api documentation", "navigational", "fintech_infrastructure", "eurc"),
    ("eurc reserve attestation pdf", "navigational", "stablecoins", "eurc"),

    # --- PYUSD / PayPal ---
    ("how pyusd stablecoin works on solana", "informational", "stablecoins", "pyusd"),
    ("who issues pyusd for paypal", "informational", "stablecoins", "pyusd"),
    ("pyusd freeze and wipe contract functions explained", "informational", "compliance_regulation", "pyusd"),
    ("pyusd vs usdc for consumer checkout", "commercial", "stablecoins", "pyusd"),
    ("pyusd rewards rate vs high yield savings", "commercial", "treasury_yield", "pyusd"),
    ("buy pyusd in paypal app", "transactional", "wallets_exchanges", "pyusd"),
    ("transfer pyusd to external wallet", "transactional", "wallets_exchanges", "pyusd"),
    ("paypal pyusd terms and conditions", "navigational", "compliance_regulation", "pyusd"),
    ("paxos pyusd attestation page", "navigational", "stablecoins", "pyusd"),

    # --- DAI / USDS / Maker ---
    ("how crypto backed stablecoins like dai stay pegged", "informational", "stablecoins", "dai"),
    ("dai savings rate ssr mechanism explained", "informational", "treasury_yield", "dai"),
    ("what changed between dai and usds", "informational", "stablecoins", "dai"),
    ("dai vs usdc for corporate treasury risk", "commercial", "treasury_yield", "dai"),
    ("decentralized stablecoins comparison 2026", "commercial", "stablecoins", "dai"),
    ("deposit dai into sky savings rate", "transactional", "treasury_yield", "dai"),
    ("mint dai against tokenized t-bills", "transactional", "treasury_yield", "dai"),
    ("sky money portal login", "navigational", "treasury_yield", "dai"),
    ("makerdao oasis app", "navigational", "wallets_exchanges", "dai"),

    # --- USDe / Synthetic Dollars ---
    ("how delta neutral synthetic dollar usde works", "informational", "stablecoins", "usde"),
    ("funding rate risk in yield bearing stablecoins", "informational", "treasury_yield", "usde"),
    ("ethena usde vs tokenized money market funds", "commercial", "treasury_yield", "usde"),
    ("highest risk adjusted stablecoin yields", "commercial", "treasury_yield", "usde"),
    ("stake usde for susde", "transactional", "treasury_yield", "usde"),
    ("ethena labs dashboard", "navigational", "treasury_yield", "usde"),

    # --- RLUSD / Ripple ---
    ("ripple rlusd stablecoin use cases", "informational", "cross_border_payments", "rlusd"),
    ("nydfs trust charter for rlusd explained", "informational", "compliance_regulation", "rlusd"),
    ("rlusd vs usdc for bank cross border liquidity", "commercial", "cross_border_payments", "rlusd"),
    ("enable rlusd payouts in enterprise treasury", "transactional", "cross_border_payments", "rlusd"),
    ("ripple rlusd transparency portal", "navigational", "stablecoins", "rlusd"),

    # --- Paxos / USDP / USDG ---
    ("what is paxos global dollar usdg", "informational", "stablecoins", "paxos"),
    ("how nydfs regulates fiat backed stablecoins", "informational", "compliance_regulation", "paxos"),
    ("paxos vs circle institutional issuer comparison", "commercial", "stablecoins", "paxos"),
    ("open paxos institutional settlement account", "transactional", "fintech_infrastructure", "paxos"),
    ("paxos client portal sign in", "navigational", "fintech_infrastructure", "paxos"),

    # --- Tokenized T-Bills & Treasury Yield ---
    ("what are tokenized treasury bills", "informational", "treasury_yield", "treasury_tbills"),
    ("how corporate treasurers earn yield on idle cash", "informational", "treasury_yield", "treasury_tbills"),
    ("accounting treatment of stablecoins vs money market tokens", "informational", "compliance_regulation", "treasury_tbills"),
    ("ondo usdy vs blackrock buidl vs franklin benji", "commercial", "treasury_yield", "treasury_tbills"),
    ("best yield bearing stablecoins for fintech startups", "commercial", "treasury_yield", "treasury_tbills"),
    ("tokenized t-bill platform fees comparison", "commercial", "treasury_yield", "treasury_tbills"),
    ("invest corporate treasury in tokenized t-bills", "transactional", "treasury_yield", "treasury_tbills"),
    ("redeem buidl tokens to usdc instant", "transactional", "treasury_yield", "treasury_tbills"),
    ("ondo finance institutional login", "navigational", "treasury_yield", "treasury_tbills"),

    # --- MiCA & EU Regulation ---
    ("eu mica stablecoin rules summary", "informational", "compliance_regulation", "mica"),
    ("difference between emt and art under mica", "informational", "compliance_regulation", "mica"),
    ("mica transaction cap for non euro stablecoins", "informational", "compliance_regulation", "mica"),
    ("mica compliance software vendors for exchanges", "commercial", "compliance_regulation", "mica"),
    ("best emi license jurisdictions in europe", "commercial", "compliance_regulation", "mica"),
    ("file mica whitepaper notification", "transactional", "compliance_regulation", "mica"),
    ("esma mica register search", "navigational", "compliance_regulation", "mica"),

    # --- US Stablecoin Legislation (GENIUS / STABLE Act) ---
    ("us federal stablecoin bill reserve requirements", "informational", "compliance_regulation", "us_stablecoin_law"),
    ("state vs federal charter for stablecoin issuers", "informational", "compliance_regulation", "us_stablecoin_law"),
    ("can non banks issue payment stablecoins in the us", "informational", "compliance_regulation", "us_stablecoin_law"),
    ("fintech legal counsel for stablecoin licensing", "commercial", "compliance_regulation", "us_stablecoin_law"),
    ("apply for state money transmitter license", "transactional", "compliance_regulation", "us_stablecoin_law"),
    ("occ interpretive letter crypto custody pdf", "navigational", "compliance_regulation", "us_stablecoin_law"),

    # --- KYB / AML / Travel Rule ---
    ("what is crypto travel rule for vasps", "informational", "compliance_regulation", "kyb_aml"),
    ("how blockchain analytics detects sanctions exposure", "informational", "compliance_regulation", "kyb_aml"),
    ("kyb verification checklist for fintech onboarding", "informational", "compliance_regulation", "kyb_aml"),
    ("chainalysis vs trm labs vs elliptic pricing", "commercial", "compliance_regulation", "kyb_aml"),
    ("best kyb api for global fintech startups", "commercial", "compliance_regulation", "kyb_aml"),
    ("notabene vs sygna travel rule solution", "commercial", "compliance_regulation", "kyb_aml"),
    ("integrate wallet screening api", "transactional", "compliance_regulation", "kyb_aml"),
    ("book kyb compliance demo", "transactional", "compliance_regulation", "kyb_aml"),
    ("trm labs login", "navigational", "compliance_regulation", "kyb_aml"),
    ("persona kyb dashboard", "navigational", "compliance_regulation", "kyb_aml"),

    # --- Stripe / Stablecoin Checkout ---
    ("how stripe stablecoin payouts work", "informational", "fintech_infrastructure", "stripe"),
    ("stripe crypto onramp supported countries", "informational", "wallets_exchanges", "stripe"),
    ("stripe vs adyen cross border pricing", "commercial", "fintech_infrastructure", "stripe"),
    ("stripe connect vs bridge for stablecoin payouts", "commercial", "fintech_infrastructure", "stripe"),
    ("enable usdc payments in stripe checkout", "transactional", "fintech_infrastructure", "stripe"),
    ("create stripe treasury financial account", "transactional", "treasury_yield", "stripe"),
    ("stripe dashboard login", "navigational", "fintech_infrastructure", "stripe"),
    ("stripe api reference webhooks", "navigational", "fintech_infrastructure", "stripe"),

    # --- Adyen / Enterprise Acquiring ---
    ("what is interchange plus pricing in acquiring", "informational", "fintech_infrastructure", "adyen"),
    ("how network tokenization improves auth rates", "informational", "fintech_infrastructure", "adyen"),
    ("adyen vs checkout.com for global enterprise", "commercial", "fintech_infrastructure", "adyen"),
    ("request adyen enterprise pricing quote", "transactional", "fintech_infrastructure", "adyen"),
    ("adyen customer area login", "navigational", "fintech_infrastructure", "adyen"),
    ("adyen docs drop-in integration", "navigational", "fintech_infrastructure", "adyen"),

    # --- Wise / Airwallex / FX Fintech ---
    ("how multi currency virtual ibans work", "informational", "cross_border_payments", "wise_fx"),
    ("mid market fx rate vs correspondent banking markup", "informational", "cross_border_payments", "wise_fx"),
    ("wise business vs airwallex vs mercury", "commercial", "cross_border_payments", "wise_fx"),
    ("cheapest way to pay international contractors in usd", "commercial", "cross_border_payments", "wise_fx"),
    ("open multi currency business account online", "transactional", "cross_border_payments", "wise_fx"),
    ("send mass batch payout via wise api", "transactional", "cross_border_payments", "wise_fx"),
    ("wise business sign in", "navigational", "cross_border_payments", "wise_fx"),
    ("airwallex web app login", "navigational", "cross_border_payments", "wise_fx"),

    # --- FedNow / Instant Rails ---
    ("fednow vs rtp settlement limits", "informational", "cross_border_payments", "fednow"),
    ("is fednow available 24/7 for fintechs", "informational", "cross_border_payments", "fednow"),
    ("fednow vs stablecoins for instant b2b settlement", "commercial", "cross_border_payments", "fednow"),
    ("best fednow sponsor banks for fintech apps", "commercial", "fintech_infrastructure", "fednow"),
    ("connect app to fednow instant payments api", "transactional", "fintech_infrastructure", "fednow"),
    ("federal reserve fednow service status", "navigational", "cross_border_payments", "fednow"),

    # --- SEPA / SEPA Instant ---
    ("sepa instant credit transfer cutoff and limits", "informational", "cross_border_payments", "sepa"),
    ("eu instant payments regulation mandatory deadline", "informational", "compliance_regulation", "sepa"),
    ("sepa instant vs eurc on base fees", "commercial", "cross_border_payments", "sepa"),
    ("best iban provider for european fintech", "commercial", "fintech_infrastructure", "sepa"),
    ("automate sepa instant payouts api", "transactional", "fintech_infrastructure", "sepa"),
    ("epc sepa rulebook download", "navigational", "compliance_regulation", "sepa"),

    # --- ACH / Same-Day ACH ---
    ("ach return codes r01 r02 r10 explained", "informational", "fintech_infrastructure", "ach"),
    ("how long does same day ach take to settle", "informational", "cross_border_payments", "ach"),
    ("ach vs wire transfer vs stablecoin costs", "commercial", "cross_border_payments", "ach"),
    ("best ach payment processor for saas b2b", "commercial", "fintech_infrastructure", "ach"),
    ("start accepting ach direct debit online", "transactional", "fintech_infrastructure", "ach"),
    ("nacha operating rules portal", "navigational", "compliance_regulation", "ach"),

    # --- SWIFT / Correspondent Banking ---
    ("what is swift gpi tracking uetr", "informational", "cross_border_payments", "swift"),
    ("iso 20022 migration impact on cross border wires", "informational", "cross_border_payments", "swift"),
    ("swift gpi vs stablecoin rails settlement speed", "commercial", "cross_border_payments", "swift"),
    ("alternatives to swift for emerging market payouts", "commercial", "cross_border_payments", "swift"),
    ("send international wire transfer corporate account", "transactional", "cross_border_payments", "swift"),
    ("swift bic code lookup tool", "navigational", "cross_border_payments", "swift"),

    # --- Bridge / Stablecoin Orchestration ---
    ("what is stablecoin payment orchestration", "informational", "fintech_infrastructure", "bridge_orchestration"),
    ("how fiat to stablecoin virtual accounts work", "informational", "fintech_infrastructure", "bridge_orchestration"),
    ("bridge xyz vs zero hash vs bvnk", "commercial", "fintech_infrastructure", "bridge_orchestration"),
    ("best stablecoin orchestration api for latin america", "commercial", "cross_border_payments", "bridge_orchestration"),
    ("launch virtual usd account with stablecoin settlement", "transactional", "fintech_infrastructure", "bridge_orchestration"),
    ("bridge api sandbox keys", "navigational", "fintech_infrastructure", "bridge_orchestration"),

    # --- Fireblocks / MPC Custody ---
    ("what is mpc wallet security for institutions", "informational", "wallets_exchanges", "fireblocks_custody"),
    ("multisig vs mpc custody for fintech treasury", "commercial", "wallets_exchanges", "fireblocks_custody"),
    ("fireblocks vs anchorage vs bitgo pricing", "commercial", "wallets_exchanges", "fireblocks_custody"),
    ("deploy institutional mpc treasury vault", "transactional", "wallets_exchanges", "fireblocks_custody"),
    ("fireblocks console login", "navigational", "wallets_exchanges", "fireblocks_custody"),

    # --- On/Off-Ramps & Emerging Market Liquidity ---
    ("what causes crypto onramp fx spread", "informational", "wallets_exchanges", "on_off_ramps"),
    ("how local payment rails connect to usdc liquidity", "informational", "cross_border_payments", "on_off_ramps"),
    ("moonpay vs transak vs alchemy pay fees", "commercial", "wallets_exchanges", "on_off_ramps"),
    ("best stablecoin offramp for africa and latam", "commercial", "cross_border_payments", "on_off_ramps"),
    ("embed fiat to usdc onramp widget", "transactional", "fintech_infrastructure", "on_off_ramps"),
    ("yellow card api documentation", "navigational", "fintech_infrastructure", "on_off_ramps"),

    # --- Embedded Finance / BaaS / Ledger ---
    ("what is banking as a service baas architecture", "informational", "fintech_infrastructure", "baas_ledger"),
    ("double entry ledger design for fintech wallets", "informational", "fintech_infrastructure", "baas_ledger"),
    ("fdic pass through insurance requirements for baas", "informational", "compliance_regulation", "baas_ledger"),
    ("unit vs synctera vs treasury prime", "commercial", "fintech_infrastructure", "baas_ledger"),
    ("modern treasury vs tigerbeetle vs formance", "commercial", "fintech_infrastructure", "baas_ledger"),
    ("launch branded fintech debit card program", "transactional", "fintech_infrastructure", "baas_ledger"),
    ("formance ledger github", "navigational", "fintech_infrastructure", "baas_ledger"),

    # --- Cross-Chain Bridging / CCIP / CCTP ---
    ("burn and mint vs lock and mint stablecoin bridging", "informational", "stablecoins", "cctp_bridging"),
    ("how circle cctp eliminates wrapped asset risk", "informational", "stablecoins", "cctp_bridging"),
    ("cctp vs layerzero vs chainlink ccip for stablecoins", "commercial", "fintech_infrastructure", "cctp_bridging"),
    ("bridge usdc from ethereum to arbitrum low cost", "transactional", "wallets_exchanges", "cctp_bridging"),
    ("chainlink ccip explorer", "navigational", "fintech_infrastructure", "cctp_bridging"),

    # --- Ambiguous / Short-Tail & Boundary Queries (realistic hard cases) ---
    ("stablecoin api", "commercial", "fintech_infrastructure", "bridge_orchestration"),
    ("usdc settlement", "informational", "cross_border_payments", "usdc"),
    ("fintech compliance software", "commercial", "compliance_regulation", "kyb_aml"),
    ("usdt fees", "informational", "stablecoins", "usdt"),
    ("circle api pricing", "commercial", "fintech_infrastructure", "usdc"),
    ("stripe stablecoins", "informational", "fintech_infrastructure", "stripe"),
    ("fednow api", "navigational", "fintech_infrastructure", "fednow"),
    ("buy eurc", "transactional", "wallets_exchanges", "eurc"),
    ("pyusd yield", "informational", "treasury_yield", "pyusd"),
    ("wise fees", "informational", "cross_border_payments", "wise_fx"),
    ("ach api", "commercial", "fintech_infrastructure", "ach"),
    ("mica stablecoins", "informational", "compliance_regulation", "mica"),
    ("paxos trust", "navigational", "compliance_regulation", "paxos"),
    ("b2b stablecoin payouts", "commercial", "cross_border_payments", "bridge_orchestration"),
    ("corporate treasury t-bills", "informational", "treasury_yield", "treasury_tbills"),
    ("mpc wallet", "informational", "wallets_exchanges", "fireblocks_custody"),
    ("cross border wire cost", "informational", "cross_border_payments", "swift"),
    ("send usdc", "transactional", "wallets_exchanges", "usdc"),
    ("sepa instant", "informational", "cross_border_payments", "sepa"),
    ("adyen docs", "navigational", "fintech_infrastructure", "adyen"),

    # --- Implicit-Intent / Real-World Fintech & Stablecoin Queries (no textbook cue words) ---
    ("usdc depeg march 2023 silicon valley bank", "informational", "stablecoins", "usdc"),
    ("circle reserve fund blackrock composition", "informational", "stablecoins", "usdc"),
    ("usdt tron energy fee savings", "informational", "stablecoins", "usdt"),
    ("eurc liquidity pools base aerodrome", "informational", "stablecoins", "eurc"),
    ("pyusd solana token extensions confidential transfers", "informational", "stablecoins", "pyusd"),
    ("makerdao endgame sky rebrand", "informational", "stablecoins", "dai"),
    ("ethena susde negative funding risk", "informational", "treasury_yield", "usde"),
    ("rlusd enterprise liquidity corridors", "informational", "cross_border_payments", "rlusd"),
    ("paxos usdg yield sharing model", "informational", "stablecoins", "paxos"),
    ("mica e-money token capital adequacy", "informational", "compliance_regulation", "mica"),
    ("genius act state vs federal stablecoin threshold", "informational", "compliance_regulation", "us_stablecoin_law"),
    ("vasp travel rule threshold fatf", "informational", "compliance_regulation", "kyb_aml"),
    ("stripe bridge stablecoin acquisition rationale", "informational", "fintech_infrastructure", "stripe"),
    ("iso 20022 swift pacs.008 remittance fields", "informational", "cross_border_payments", "swift"),
    ("fednow liquidity management credit union", "informational", "cross_border_payments", "fednow"),
    ("tigerbeetle financial accounting database architecture", "informational", "fintech_infrastructure", "baas_ledger"),

    ("circle vs paxos enterprise minting", "commercial", "stablecoins", "paxos"),
    ("usdc vs eurc multi currency treasury", "commercial", "treasury_yield", "eurc"),
    ("b2b stablecoin payment providers europe", "commercial", "cross_border_payments", "mica"),
    ("institutional stablecoin onramp providers", "commercial", "wallets_exchanges", "on_off_ramps"),
    ("cross border contractor payout platforms", "commercial", "cross_border_payments", "wise_fx"),
    ("automated kyb verification tools", "commercial", "compliance_regulation", "kyb_aml"),
    ("enterprise mpc wallet vendors", "commercial", "wallets_exchanges", "fireblocks_custody"),
    ("embedded banking sponsor bank partners", "commercial", "fintech_infrastructure", "baas_ledger"),
    ("yield bearing stablecoins safety ranking", "commercial", "treasury_yield", "usde"),
    ("cross chain stablecoin bridges security audit", "commercial", "fintech_infrastructure", "cctp_bridging"),
    ("sepa instant banking partners", "commercial", "cross_border_payments", "sepa"),
    ("same day ach api providers", "commercial", "fintech_infrastructure", "ach"),

    ("usdc to ngn bank payout", "transactional", "cross_border_payments", "on_off_ramps"),
    ("eurc to usd treasury swap", "transactional", "wallets_exchanges", "eurc"),
    ("circle mint business application", "transactional", "stablecoins", "usdc"),
    ("usdt corporate settlement onboarding", "transactional", "cross_border_payments", "usdt"),
    ("pyusd merchant checkout plugin", "transactional", "fintech_infrastructure", "pyusd"),
    ("dai treasury vault setup", "transactional", "treasury_yield", "dai"),
    ("tokenized t-bill kyc onboarding", "transactional", "treasury_yield", "treasury_tbills"),
    ("fednow sponsor bank inquiry", "transactional", "fintech_infrastructure", "fednow"),
    ("stripe connect express onboarding", "transactional", "fintech_infrastructure", "stripe"),
    ("wise business account setup", "transactional", "cross_border_payments", "wise_fx"),
    ("fireblocks sandbox workspace", "transactional", "wallets_exchanges", "fireblocks_custody"),
    ("bridge virtual account creation", "transactional", "fintech_infrastructure", "bridge_orchestration"),

    ("circle developer console", "navigational", "fintech_infrastructure", "usdc"),
    ("tether transparency attestation", "navigational", "stablecoins", "usdt"),
    ("paxos trust company charter", "navigational", "compliance_regulation", "paxos"),
    ("blackrock buidl etherscan", "navigational", "treasury_yield", "treasury_tbills"),
    ("esma register crypto asset service providers", "navigational", "compliance_regulation", "mica"),
    ("nacha ach rules online", "navigational", "compliance_regulation", "ach"),
    ("swift gpi tracker", "navigational", "cross_border_payments", "swift"),
    ("stripe crypto docs", "navigational", "fintech_infrastructure", "stripe"),
    ("adyen api status", "navigational", "fintech_infrastructure", "adyen"),
    ("airwallex help center", "navigational", "cross_border_payments", "wise_fx"),
    ("chainalysis reactor", "navigational", "compliance_regulation", "kyb_aml"),
    ("bridge xyz changelog", "navigational", "fintech_infrastructure", "bridge_orchestration"),
]

# Controlled natural variations per intent (diverse linguistic styles, not single templates)
_PARAPHRASE_PREFIXES: dict[str, list[str]] = {
    "informational": ["guide to", "understanding", "explained:", "overview of"],
    "commercial": ["compare", "top options for", "review:", "alternatives for"],
    "transactional": ["how to start", "get", "sign up for", "enable"],
    "navigational": ["official", "direct link", "portal for", "docs for"],
}


def build_fintech_intent_dataset(include_paraphrases: bool = True) -> pd.DataFrame:
    """Build the curated Stablecoin & Fintech Search Intent dataset.

    Every row retains `entity_group` so cross-validation can group by entity and prevent
    memorization of brand or stablecoin names across folds.
    """
    rows: list[dict[str, str]] = []
    for idx, (query, seo_intent, sub_vertical, entity_group) in enumerate(CURATED_FINTECH_QUERIES):
        rows.append(
            {
                "query_id": f"ft_{idx:04d}",
                "query": query,
                "seo_intent": seo_intent,
                "broder_intent": SEO_TO_BRODER[seo_intent],
                "sub_vertical": sub_vertical,
                "entity_group": entity_group,
                "is_paraphrase": "false",
            }
        )

    if include_paraphrases:
        rng = np.random.default_rng(RANDOM_SEED)
        base_len = len(rows)
        # Generate restrained, natural SEO long-tail variants while preserving entity_group
        for i, (query, seo_intent, sub_vertical, entity_group) in enumerate(CURATED_FINTECH_QUERIES):
            words = query.split()
            if len(words) < 3:
                continue
            # Add a realistic SEO modifier variant for ~75% of multi-word queries
            if rng.random() > 0.75:
                continue
            if seo_intent == "informational" and not query.startswith(("what ", "how ", "why ", "is ")):
                variant = f"{query} explained"
            elif seo_intent == "commercial" and "2026" not in query:
                variant = f"{query} for fintechs"
            elif seo_intent == "transactional" and "online" not in query:
                variant = f"{query} instant"
            elif seo_intent == "navigational" and "official" not in query:
                variant = f"official {query}"
            else:
                prefix = _PARAPHRASE_PREFIXES[seo_intent][i % len(_PARAPHRASE_PREFIXES[seo_intent])]
                variant = f"{prefix} {query}"

            rows.append(
                {
                    "query_id": f"ft_{base_len + len(rows):04d}",
                    "query": variant.strip(),
                    "seo_intent": seo_intent,
                    "broder_intent": SEO_TO_BRODER[seo_intent],
                    "sub_vertical": sub_vertical,
                    "entity_group": entity_group,
                    "is_paraphrase": "true",
                }
            )

    df = pd.DataFrame(rows).drop_duplicates(subset=["query"]).reset_index(drop=True)
    return df


# --- GSC Keyword Cannibalization & Query-Page Matching Benchmark ---

FINTECH_SITES: list[dict[str, str]] = [
    {"site_id": "novapay-rails.io", "focus": "stablecoin payouts"},
    {"site_id": "pegflow-treasury.com", "focus": "corporate treasury"},
    {"site_id": "vericlear-kyb.io", "focus": "compliance and kyb"},
    {"site_id": "remitbridge.co", "focus": "cross-border remittances"},
    {"site_id": "solaris-mint.xyz", "focus": "stablecoin issuance"},
    {"site_id": "achlink-api.dev", "focus": "instant payment apis"},
    {"site_id": "europeg-labs.eu", "focus": "euro stablecoin & mica"},
    {"site_id": "vaultledger.io", "focus": "mpc custody"},
    {"site_id": "rampstack.com", "focus": "fiat on/off ramps"},
    {"site_id": "finshield-aml.ai", "focus": "travel rule & sanctions"},
    {"site_id": "treasurystack.co", "focus": "tokenized t-bills"},
    {"site_id": "crossrail.network", "focus": "b2b fx settlement"},
]

# Archetypes of query-page clusters encountered in fintech/stablecoin SEO audits
# Archetypes of query-page clusters encountered in fintech/stablecoin SEO audits.
# Sites draw subsets with entity/topic substitutions so no query string repeats identically
# across all sites and models must generalize via competition, similarity, and intent signals.
_SITE_ENTITIES: dict[str, dict[str, str]] = {
    "novapay-rails.io": {"brand": "novapay", "asset": "usdc", "rail": "solana"},
    "pegflow-treasury.com": {"brand": "pegflow", "asset": "usds", "rail": "base"},
    "vericlear-kyb.io": {"brand": "vericlear", "asset": "eurc", "rail": "sepa"},
    "remitbridge.co": {"brand": "remitbridge", "asset": "usdt", "rail": "tron"},
    "solaris-mint.xyz": {"brand": "solaris", "asset": "pyusd", "rail": "ethereum"},
    "achlink-api.dev": {"brand": "achlink", "asset": "usdc", "rail": "ach"},
    "europeg-labs.eu": {"brand": "europeg", "asset": "eurc", "rail": "sepa instant"},
    "vaultledger.io": {"brand": "vaultledger", "asset": "dai", "rail": "arbitrum"},
    "rampstack.com": {"brand": "rampstack", "asset": "usdc", "rail": "polygon"},
    "finshield-aml.ai": {"brand": "finshield", "asset": "usdt", "rail": "ethereum"},
    "treasurystack.co": {"brand": "treasurystack", "asset": "usdy", "rail": "base"},
    "crossrail.network": {"brand": "crossrail", "asset": "rlusd", "rail": "xrpl"},
}

_CANNIBALIZATION_TEMPLATES: list[dict[str, object]] = [
    # 1. Harmful split: two competing blog posts / guides targeting the same query
    {
        "query": "{asset} cross border settlement",
        "query_intent": "informational",
        "is_cannibalized": 1,
        "cannibalization_type": "split_competing_pages",
        "recommended_action": "Consolidate & 301 Redirect",
        "pages": [
            ("/blog/{asset}-cross-border-settlement-guide", "{ASSET} Cross Border Settlement Guide", "blog", 0.52, 7.8),
            ("/learn/cross-border-{asset}-rails", "Cross-Border {ASSET} Payment Rails Explained", "blog", 0.48, 8.6),
        ],
    },
    # 2. Harmful intent mismatch: blog/glossary outranking or splitting money page
    {
        "query": "{asset} payout api",
        "query_intent": "transactional",
        "is_cannibalized": 1,
        "cannibalization_type": "intent_mismatch_collision",
        "recommended_action": "De-optimize Blog / Boost Product Page",
        "pages": [
            ("/blog/what-is-a-{asset}-payout-api", "What Is a {ASSET} Payout API?", "blog", 0.57, 6.2),
            ("/products/{asset}-payout-api", "Enterprise {ASSET} Payout API | Start Free", "product", 0.43, 9.4),
        ],
    },
    # 3. Harmful intent mismatch + 3-way split
    {
        "query": "best kyb verification software for {rail} fintech",
        "query_intent": "commercial",
        "is_cannibalized": 1,
        "cannibalization_type": "intent_mismatch_collision",
        "recommended_action": "Consolidate to Comparison Landing Page",
        "pages": [
            ("/glossary/what-is-kyb-{rail}", "KYB Definition for {RAIL} Fintech Teams", "glossary", 0.36, 10.5),
            ("/blog/kyb-verification-checklist-{rail}", "{RAIL} KYB Verification Checklist", "blog", 0.34, 11.2),
            ("/solutions/kyb-software-{rail}", "Automated {RAIL} KYB Verification Software", "product", 0.30, 12.1),
        ],
    },
    # 4. Harmful regional duplicate without localization
    {
        "query": "mica compliant {asset} stablecoin",
        "query_intent": "commercial",
        "is_cannibalized": 1,
        "cannibalization_type": "regional_duplicate",
        "recommended_action": "Add Canonical / Hreflang or Merge",
        "pages": [
            ("/{asset}-mica-compliance", "MiCA Compliant {ASSET} Stablecoin Platform", "product", 0.44, 7.1),
            ("/eu/{asset}-mica-compliance", "MiCA Compliant {ASSET} Stablecoin Platform (EU)", "product", 0.35, 8.4),
            ("/uk/{asset}-mica-compliance", "MiCA Compliant {ASSET} Stablecoin Platform (UK)", "product", 0.21, 13.7),
        ],
    },
    # 5. Harmful comparison vs blog split
    {
        "query": "{asset} vs swift wire transfer fees",
        "query_intent": "commercial",
        "is_cannibalized": 1,
        "cannibalization_type": "split_competing_pages",
        "recommended_action": "Merge Comparison into Canonical Hub",
        "pages": [
            ("/compare/{asset}-vs-swift", "{ASSET} vs SWIFT Wire Transfer Fees Compared", "comparison", 0.54, 5.9),
            ("/blog/swift-vs-{asset}-fees-2026", "SWIFT vs {ASSET} Cost Breakdown 2026", "blog", 0.46, 7.0),
        ],
    },
    # 6. Harmful docs vs product collision
    {
        "query": "integrate {rail} instant payments api",
        "query_intent": "transactional",
        "is_cannibalized": 1,
        "cannibalization_type": "split_competing_pages",
        "recommended_action": "Differentiate Intent & Internal Link",
        "pages": [
            ("/docs/{rail}-quickstart", "{RAIL} Instant Payments API Quickstart", "docs", 0.49, 6.4),
            ("/products/{rail}-api", "{RAIL} Instant Payments API Integration", "product", 0.51, 6.8),
        ],
    },
    # 7. Harmful 3-page treasury split
    {
        "query": "corporate treasury {asset} yield",
        "query_intent": "commercial",
        "is_cannibalized": 1,
        "cannibalization_type": "split_competing_pages",
        "recommended_action": "Consolidate & 301 Redirect",
        "pages": [
            ("/blog/{asset}-treasury-guide", "Corporate Treasury {ASSET} Yield Guide", "blog", 0.39, 9.2),
            ("/insights/idle-cash-{asset}-yield", "Earning Yield on Idle Cash via {ASSET}", "blog", 0.33, 10.8),
            ("/products/{asset}-treasury-yield", "Institutional {ASSET} Treasury Yield", "product", 0.28, 12.6),
        ],
    },
    # 8. Harmful glossary outranking transactional onboarding page
    {
        "query": "open {asset} corporate settlement account",
        "query_intent": "transactional",
        "is_cannibalized": 1,
        "cannibalization_type": "intent_mismatch_collision",
        "recommended_action": "Add Clear CTA / Redirect Overlapping Guide",
        "pages": [
            ("/learn/corporate-{asset}-accounts", "How Corporate {ASSET} Accounts Work", "blog", 0.61, 8.2),
            ("/signup/{asset}-corporate-account", "Open a Corporate {ASSET} Settlement Account", "signup", 0.39, 13.4),
        ],
    },
    # 9. Benign: single dominant winner + minor sitelink
    {
        "query": "what is travel rule for {asset}",
        "query_intent": "informational",
        "is_cannibalized": 0,
        "cannibalization_type": "none_single_winner",
        "recommended_action": "No Action (Healthy Primary Owner)",
        "pages": [
            ("/glossary/crypto-travel-rule-{asset}", "What Is the Travel Rule for {ASSET}?", "glossary", 0.91, 1.8),
            ("/products/travel-rule-compliance", "Automated Travel Rule Compliance", "product", 0.09, 19.4),
        ],
    },
    # 10. Benign: dominant pricing page + sitelink product
    {
        "query": "{brand} custody vault pricing",
        "query_intent": "commercial",
        "is_cannibalized": 0,
        "cannibalization_type": "none_single_winner",
        "recommended_action": "No Action (Healthy Sitelink Pair)",
        "pages": [
            ("/pricing", "{BRAND} Enterprise Custody Pricing & Plans", "pricing", 0.87, 2.1),
            ("/products/mpc-vault", "Institutional MPC Custody Vault", "product", 0.13, 4.9),
        ],
    },
    # 11. Benign: distinct sub-intents (navigational docs vs commercial overview)
    {
        "query": "{brand} {rail} bridge api",
        "query_intent": "navigational",
        "is_cannibalized": 0,
        "cannibalization_type": "none_distinct_intent",
        "recommended_action": "No Action (Distinct Docs vs Product Intent)",
        "pages": [
            ("/docs/{rail}-api-reference", "{BRAND} {RAIL} Bridge API Reference Docs", "docs", 0.84, 1.4),
            ("/products/{rail}-bridge", "Cross-Chain {RAIL} Bridge", "product", 0.16, 4.2),
        ],
    },
    # 12. Benign: single URL only
    {
        "query": "{rail} webhook error codes explained",
        "query_intent": "informational",
        "is_cannibalized": 0,
        "cannibalization_type": "none_single_winner",
        "recommended_action": "No Action (Single URL)",
        "pages": [
            ("/docs/{rail}-webhook-errors", "{RAIL} Webhook Error Codes Explained", "docs", 1.0, 2.3),
        ],
    },
    # 13. Benign: navigational brand + login sitelink
    {
        "query": "{brand} treasury portal login",
        "query_intent": "navigational",
        "is_cannibalized": 0,
        "cannibalization_type": "none_single_winner",
        "recommended_action": "No Action (Healthy Brand Navigation)",
        "pages": [
            ("/login", "Sign In | {BRAND} Treasury Portal", "login", 0.93, 1.1),
            ("/", "{BRAND} Modern Stablecoin Treasury Platform", "home", 0.07, 2.4),
        ],
    },
    # 14. Benign: healthy informational pillar + minor subpage
    {
        "query": "how fiat to {asset} onramps work",
        "query_intent": "informational",
        "is_cannibalized": 0,
        "cannibalization_type": "none_single_winner",
        "recommended_action": "No Action (Healthy Primary Owner)",
        "pages": [
            ("/learn/fiat-to-{asset}-onramps", "How Fiat-to-{ASSET} Onramps Work", "blog", 0.88, 2.7),
            ("/docs/onramp-widget", "Onramp Widget Integration Docs", "docs", 0.12, 16.2),
        ],
    },
    # 15. Harmful: two product pages competing on same commercial query
    {
        "query": "multi currency virtual iban for {asset} payouts",
        "query_intent": "commercial",
        "is_cannibalized": 1,
        "cannibalization_type": "split_competing_pages",
        "recommended_action": "Consolidate & 301 Redirect",
        "pages": [
            ("/products/virtual-ibans-{asset}", "Multi-Currency Virtual IBANs for {ASSET}", "product", 0.53, 6.7),
            ("/solutions/global-fintech-iban", "Global Fintech Virtual IBAN Infrastructure", "product", 0.47, 7.9),
        ],
    },
    # 16. Benign: 3-URL brand sitelink cluster where homepage owns >80%
    {
        "query": "{brand} stablecoin platform",
        "query_intent": "navigational",
        "is_cannibalized": 0,
        "cannibalization_type": "none_single_winner",
        "recommended_action": "No Action (Healthy Brand Sitelinks)",
        "pages": [
            ("/", "{BRAND} | Enterprise Stablecoin Infrastructure", "home", 0.82, 1.0),
            ("/pricing", "{BRAND} Pricing", "pricing", 0.11, 1.9),
            ("/docs", "{BRAND} Developer Docs", "docs", 0.07, 2.6),
        ],
    },
    # 17. Borderline Benign: moderate split (74/26) but distinct sub-intents & strong pos 1-3
    {
        "query": "{asset} developer sdk",
        "query_intent": "navigational",
        "is_cannibalized": 0,
        "cannibalization_type": "none_distinct_intent",
        "recommended_action": "No Action (Docs + Changelog Sub-Intent)",
        "pages": [
            ("/docs/{asset}-sdk", "{BRAND} {ASSET} Developer SDK Docs", "docs", 0.74, 1.9),
            ("/blog/announcing-{asset}-sdk-v2", "Announcing {ASSET} SDK v2 Release", "blog", 0.26, 5.4),
        ],
    },
    # 18. Borderline Harmful: 71/29 split but severe intent mismatch (glossary outranking signup)
    {
        "query": "buy {asset} corporate treasury",
        "query_intent": "transactional",
        "is_cannibalized": 1,
        "cannibalization_type": "intent_mismatch_collision",
        "recommended_action": "De-optimize Glossary / Internal Link to Signup",
        "pages": [
            ("/glossary/{asset}-treasury", "What Is {ASSET} Corporate Treasury?", "glossary", 0.71, 9.5),
            ("/signup/treasury", "Buy {ASSET} for Corporate Treasury", "signup", 0.29, 14.8),
        ],
    },
    # 19. Borderline Benign: informational long-tail with 2 pages at wide rank gap (pos 3 vs 24)
    {
        "query": "how {rail} finality prevents chargebacks",
        "query_intent": "informational",
        "is_cannibalized": 0,
        "cannibalization_type": "none_single_winner",
        "recommended_action": "No Action (Secondary Page Ranks Deeply)",
        "pages": [
            ("/blog/{rail}-finality-chargebacks", "How {RAIL} Finality Prevents Chargebacks", "blog", 0.78, 3.1),
            ("/docs/{rail}-architecture", "{RAIL} Settlement Architecture", "docs", 0.22, 24.5),
        ],
    },
    # 20. Borderline Harmful: two comparison pages split 68/32 at positions 7 & 9
    {
        "query": "{brand} vs traditional correspondent banking",
        "query_intent": "commercial",
        "is_cannibalized": 1,
        "cannibalization_type": "split_competing_pages",
        "recommended_action": "Consolidate Comparison Pages",
        "pages": [
            ("/compare/{brand}-vs-banks", "{BRAND} vs Correspondent Banking", "comparison", 0.68, 7.2),
            ("/blog/correspondent-banking-vs-{brand}", "Why {BRAND} Beats Correspondent Banks", "blog", 0.32, 9.4),
        ],
    },
    # 21. Overlapping Benign: 58/42 split, genuinely distinct sub-intents (docs vs pricing) & strong CTR
    {
        "query": "{brand} {asset} api",
        "query_intent": "navigational",
        "is_cannibalized": 0,
        "cannibalization_type": "none_distinct_intent",
        "recommended_action": "No Action (Distinct Developer & Commercial Intents)",
        "pages": [
            ("/docs/{asset}-api", "{BRAND} {ASSET} API Reference", "docs", 0.58, 1.8),
            ("/pricing/{asset}-api", "{BRAND} {ASSET} API Pricing Tiers", "pricing", 0.42, 3.4),
        ],
    },
    # 22. Overlapping Benign: 62/38 split, glossary + interactive calculator serving different needs
    {
        "query": "{asset} settlement fee",
        "query_intent": "informational",
        "is_cannibalized": 0,
        "cannibalization_type": "none_distinct_intent",
        "recommended_action": "No Action (Complementary Guide & Calculator)",
        "pages": [
            ("/learn/{asset}-settlement-fees", "Understanding {ASSET} Settlement Fees", "blog", 0.62, 2.4),
            ("/products/fee-calculator", "{ASSET} Fee Estimator Tool", "product", 0.38, 4.7),
        ],
    },
    # 23. Overlapping Harmful: 77/23 split, but intent mismatch + depressed CTR
    {
        "query": "accept {asset} enterprise payments",
        "query_intent": "transactional",
        "is_cannibalized": 1,
        "cannibalization_type": "intent_mismatch_collision",
        "recommended_action": "De-optimize Blog / Boost Product Page",
        "pages": [
            ("/blog/why-enterprises-accept-{asset}", "Why Enterprises Accept {ASSET}", "blog", 0.77, 10.8),
            ("/products/accept-{asset}", "Accept {ASSET} Enterprise Payments", "product", 0.23, 15.6),
        ],
    },
    # 24. Overlapping Harmful: 76/24 split, two near-duplicate regional guides
    {
        "query": "{rail} compliance requirements",
        "query_intent": "informational",
        "is_cannibalized": 1,
        "cannibalization_type": "regional_duplicate",
        "recommended_action": "Add Canonical / Hreflang or Merge",
        "pages": [
            ("/eu/{rail}-compliance-guide", "{RAIL} Compliance Requirements (EU)", "blog", 0.76, 8.9),
            ("/uk/{rail}-compliance-guide", "{RAIL} Compliance Requirements (UK)", "blog", 0.24, 14.3),
        ],
    },
]


def _format_site_string(template: str, tokens: dict[str, str]) -> str:
    """Substitute site-specific brand/asset/rail tokens into query/title/path."""
    rail_slug = tokens["rail"].replace(" ", "-")
    return (
        template.replace("{brand}", tokens["brand"])
        .replace("{BRAND}", tokens["brand"].title())
        .replace("{asset}", tokens["asset"])
        .replace("{ASSET}", tokens["asset"].upper())
        .replace("{rail}", rail_slug)
        .replace("{RAIL}", tokens["rail"].upper())
    )


def _expected_ctr_from_position(pos: float, rng: np.random.Generator) -> float:
    """Approximate organic CTR curve with realistic noise."""
    base = 0.28 / (pos ** 0.72)
    noise = rng.normal(1.0, 0.12)
    return float(np.clip(base * noise, 0.002, 0.45))


def build_fintech_gsc_dataset(seed: int = RANDOM_SEED) -> pd.DataFrame:
    """Generate a realistic multi-site GSC query-page cannibalization dataset.

    All 12 fintech/stablecoin sites have distinct domains, site-specific entities,
    perturbed positions/impression shares, and ground-truth cannibalization labels.
    """
    rng = np.random.default_rng(seed)
    rows: list[dict[str, object]] = []

    for site in FINTECH_SITES:
        site_id = site["site_id"]
        tokens = _SITE_ENTITIES[site_id]
        site_scale = float(rng.uniform(0.6, 2.2))

        for tmpl_idx, tmpl in enumerate(_CANNIBALIZATION_TEMPLATES):
            # Each site sees ~80% of templates plus site-specific stochastic rank/share noise
            if rng.random() > 0.85:
                continue
            cluster_id = f"{site_id}__c{tmpl_idx:02d}"
            base_impressions = int(rng.lognormal(mean=7.2, sigma=0.85) * site_scale)
            base_impressions = max(120, min(base_impressions, 45000))

            pages: list[tuple[str, str, str, float, float]] = tmpl["pages"]  # type: ignore[assignment]
            raw_shares = np.array([p[3] for p in pages], dtype=float)
            if len(raw_shares) > 1:
                jitter = rng.normal(0.0, 0.08, size=len(raw_shares))
                raw_shares = np.clip(raw_shares + jitter, 0.03, 0.97)
                raw_shares = raw_shares / raw_shares.sum()

            query_text = _format_site_string(str(tmpl["query"]), tokens).replace("-", " ")

            for (path_t, title_t, page_type, _, base_pos), share in zip(pages, raw_shares):
                path = _format_site_string(path_t, tokens)
                title = _format_site_string(title_t, tokens)
                impr = max(15, int(round(base_impressions * float(share))))
                pos = float(np.clip(base_pos + rng.normal(0.0, 2.2), 1.0, 45.0))
                ctr = _expected_ctr_from_position(pos, rng)
                if tmpl["is_cannibalized"] == 1:
                    ctr *= float(rng.uniform(0.55, 0.95))
                else:
                    ctr *= float(rng.uniform(0.82, 1.12))
                clicks = int(round(impr * ctr))
                realized_ctr = round(clicks / impr, 4) if impr > 0 else 0.0

                rows.append(
                    {
                        "site_id": site_id,
                        "query_cluster_id": cluster_id,
                        "query": query_text,
                        "query_intent": tmpl["query_intent"],
                        "page": f"https://{site_id}{path}",
                        "page_title": title,
                        "page_type": page_type,
                        "clicks": clicks,
                        "impressions": impr,
                        "ctr": realized_ctr,
                        "position": round(pos, 2),
                        "is_cannibalized": int(tmpl["is_cannibalized"]),
                        "cannibalization_type": tmpl["cannibalization_type"],
                        "recommended_action": tmpl["recommended_action"],
                    }
                )

    return pd.DataFrame(rows)


def save_fintech_datasets(output_dir: Path = PROCESSED_DIR) -> tuple[Path, Path]:
    """Build and write both Stablecoin & Fintech SEO CSV datasets."""
    output_dir.mkdir(parents=True, exist_ok=True)
    intent_df = build_fintech_intent_dataset(include_paraphrases=True)
    gsc_df = build_fintech_gsc_dataset(seed=RANDOM_SEED)

    intent_path = output_dir / FINTECH_INTENT_PATH.name
    gsc_path = output_dir / FINTECH_GSC_PATH.name
    intent_df.to_csv(intent_path, index=False)
    gsc_df.to_csv(gsc_path, index=False)
    return intent_path, gsc_path
