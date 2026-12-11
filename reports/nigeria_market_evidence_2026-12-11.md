# Fryia NG — Nigerian market evidence snapshot

Research checked: 11 December 2026. Scope: Nigeria, cNGN baseline.

## cNGN issuer-published snapshot

The cNGN transparency page displayed as of 10 December 2026:
- Approximate circulation: ₦4.0 billion.
- Total reserves: ₦3,997,059,832.051.
- Holders: 16,507.
- Total traded volume: approximately ₦815.9 billion.
- 24-hour trading volume: approximately ₦11.3 billion.
- On-chain transaction count: 742,519.

These are issuer-published dashboard figures, not independently re-performed measurements. An on-chain holder count is not a verified unique-person or Nigeria-resident count. The issuer page describes monthly reserve attestations and links audit material; a dashboard figure is not itself an audit opinion.

Historical inconsistency: the supplied workbook reports approximately ₦4.5B supply, 16,697 holders and ₦841.9B total volume as of 5 December 2026. The issuer page on 10 December displays ~₦4B circulation, 16,507 holders and ~₦815.9B total traded volume. These snapshots differ; the later total traded-volume figure is lower. Do not interpolate, average or assume identical metric definitions. Archive both and seek metric definitions and historical snapshots.

## Network and distribution evidence

The cNGN developer documentation lists 11 network codes: BSC, Asset Chain, Bantu, Ethereum, Polygon, Tron, Base, Arc, Lisk, Solana and Monad. This establishes documented support, not equal liquidity, wallet availability, settlement speed or fees on every chain.

The issuer's public directory names platforms and infrastructure providers that support cNGN. Treat it as a discovery list. Before adding a provider to a cost comparison, verify the specific route, live availability, limits, execution quote, withdrawal method and compliance requirements.

## One provider fee schedule: Quidax

Quidax's published fee page states:
- Direct NGN bank deposit: free, apart from any bank charge.
- Direct NGN bank withdrawal: ₦200.
- Additional ₦50 stamp duty for withdrawals of ₦10,000 or more.
- USDT send fee: 0.5–5 USDT depending on network.
- General maker/taker trade fee: 0.1%; USDT/NGN and USDC/NGN maker fee: 0.07%.
- Instant swap has no stated platform fee.

A zero platform fee does not mean zero conversion cost. The quote embeds a rate; spread, slippage, network costs and withdrawal costs must be included. The page was last updated 15 June 2026, so recheck before live recommendations.

Breet's published pages provide another set of fee observations: a ₦50 NGN bank withdrawal fee; USDT sell fees listed as 1.5% up to $999, 1% for $1,000–$4,999 and 0.5% from $5,000; and outbound USDT network fees of $4 on TRC20, $0.10 on ERC20/BSC and $0.30 on Solana. These are separate fee events and should not be added blindly to a sell quote: some are outbound wallet withdrawals, while the sell fee applies to conversion. Breet also says its in-app quote shows the amount received, and fees can change. Capture the exact route and fee screen before comparing.

No cNGN-specific executable quotes or comparable, time-matched USDT/NGN and USDT/cNGN rates were captured in this research pass. The dataset therefore does not claim that cNGN is cheaper than direct USDT-to-NGN off-ramps.

## Regulatory framework

The CBN's Regulations for the Operations of Non-Security Virtual Assets in Nigeria took effect on 5 November 2026. They establish licensing and authorisation for issuers and non-issuance service providers and cover stablecoins, VASPs, payment services, platform-facilitated P2P services, custody, transfers, remittances, clearing and settlement.

The rules distinguish a Naira-referenced issuer licence (Class 1), a foreign-currency issuer licence (Class 2), Other Services Licence/Authorisation for specified non-issuance services, and Approval to Extend Permitted Activities for eligible CBN-licensed financial institutions.

The rules state that stablecoin or virtual-asset payment, transfer, settlement, remittance, merchant-acceptance or stored-value use requires an Approved Virtual Asset Payment Instrument and the relevant licence or authorisation. Token approval is not a CBN guarantee of value, reserves or convertibility. Do not infer from a historical SEC ARIP mention that every current activity is authorised under the new CBN regime. Specific cNGN issuer and service-provider status under the new rules needs direct confirmation from primary sources.

## Cost-model requirements

A credible comparison needs a route, not just a coin price:

USDT source → transfer network → exchange/bridge/swap → cNGN or NGN liquidity → bank withdrawal

For each route collect quote timestamp and expiry, input/output amount, quote-implied rate, spread, trading/swap fee, network/bridge fee, withdrawal fee and stamp duty, limits, settlement time, counterparty, route availability, source URL and evidence status.

Compare net NGN received and total percentage cost for the same input amount, network and timestamp. Keep unavailable fields null; never replace them with zero.

## Open research questions

1. Can a Nigerian user legally and practically route USDT → cNGN → NGN bank payout through an authorised provider?
2. What are all-in costs versus a direct USDT → NGN route for the same notional amount?
3. Which cNGN network has the best accessible liquidity and reliable exit route for Nigerian users?
4. Do cNGN merchant APIs support real merchant acceptance under applicable authorisation, and which merchants have production integrations?
5. What are the definitions and time windows behind circulation, holders, 24-hour volume and total traded volume?

## Primary references

- CBN regulations: https://www.cbn.gov.ng/Out/2026/CCD/REGULATIONS%20FOR%20THE%20OPERATIONS%20OF%20NON-SECURITY%20VIRTUAL%20ASSETS%20IN%20NIGERIA.pdf
- cNGN transparency: https://www.cngn.co/transparency
- cNGN network enum: https://docs.cngn.co/integrations/networks-enum
- cNGN merchant page: https://cngn.co/merchants
- cNGN exchange directory: https://cngn.co/get-cngn
- Quidax fee schedule: https://support.quidax.io/hc/en-us/articles/360016166012-What-fees-does-Quidax-charge
- Breet fee/withdrawal pages: https://breet.io/tether and https://help.breet.io/hc/breet/articles/1793703516-what-are-the-fees-for-usdt-and-usdc-withdrawals-6d96ab1b
