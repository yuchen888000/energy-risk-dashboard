# European Energy & Commodity Risk Dashboard

A multi-page risk analytics app for European energy markets, built with Python and Streamlit. One app, three pages, each designed with a different reader in mind.

**[Live Demo →](https://energy-risk-dashboard-zj3n46fw8txggaj3su3br6.streamlit.app)**

| Page | Link | Designed with … in mind | Question it answers |
|------|------|-------------------------|---------------------|
| **Risk** | [/risk](https://energy-risk-dashboard-zj3n46fw8txggaj3su3br6.streamlit.app/risk) | a trading-house middle office (risk control) | How much can we lose, are we within limits, and does the VaR model hold up? |
| **Power** | [/power](https://energy-risk-dashboard-zj3n46fw8txggaj3su3br6.streamlit.app/power) | power trading desks and utilities | How much does a German gas plant earn over its fuel and carbon costs in the hours it runs, and how much can that margin move? |
| **Market** | [/market](https://energy-risk-dashboard-zj3n46fw8txggaj3su3br6.streamlit.app/market) | data and analytics firms | Is this week's move unusual, what to watch next, and who is exposed? |

The sidebar holds the shared settings (commodity: TTF Natural Gas, WTI Crude Oil, Brent Crude Oil, Diesel (NY Harbor ULSD) or EU Carbon ETC (CARB.MI, EUR); date range), and the selection carries across pages.

## "To watch" data

The "To watch" line under each page's answer has three parts: a number that updates itself, at most one dated policy line, and which way it moves the price.

- WTI and diesel: US commercial crude and distillate stocks from the US EIA weekly series pages (no key needed), refreshed after each Wednesday release.
- TTF: EU gas storage from GIE AGSI+, which needs a free API key. Without the key the page shows the dated storage line written in `common.WATCH`.

To add the AGSI+ key on Streamlit Cloud: open the app, click **Manage app** (lower right), then the ⋮ menu, **Settings**, and the **Secrets** tab. Add this line with your own key between the quotes, then click **Save**:

```toml
AGSI_API_KEY = "your-key-here"
```

The app reads it as `st.secrets["AGSI_API_KEY"]`; if the storage line does not change within a few minutes, reboot the app from the same ⋮ menu. Never put the key in the code or in a committed file. The key comes from registering at https://agsi.gie.eu/; the API is described in GIE's API User Manual v013 (06 Mar 2025), which agsi.gie.eu links to.

## Project Context

Built as a FinTech portfolio project during my Master's in International Economics at the Geneva Graduate Institute (IHEID).

## License

MIT
