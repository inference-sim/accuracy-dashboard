import type { ReactNode } from 'react'

/**
 * A persistent note naming which figure the toggle is currently showing. EstimateBanner (the
 * secondary, faster figure) reuses the existing warn tokens (styles.css --warn-ink/--warn-bg/
 * --warn-line, the same ones .viewerror and .prov-mark.approx already use); FullRunBanner (the
 * dashboard's real accuracy data) reuses the existing accent tokens (--accent/--accent-ink/
 * --accent-soft, the same green already used for "on" controls and the totals row) rather than
 * inventing new colors either way.
 */

export function EstimateBanner() {
  return (
    <div className="disclaimer-banner" role="note">
      Showing <strong>blis estimate</strong> figures: priced analytically (a reduced or timed
      form), not stepped through the event loop like a full <strong>blis replay</strong>. Faster,
      but a secondary figure: the dashboard&rsquo;s accuracy numbers are always the full run's.
    </div>
  )
}

export function FullRunBanner() {
  return (
    <div className="confirm-banner" role="note">
      Showing <strong>full run</strong> figures: every request stepped through the event loop by
      a full <strong>blis replay</strong>. This is the dashboard&rsquo;s real accuracy data.
    </div>
  )
}

/**
 * A note a card's figures are never shown without, in the estimate banner's warn style. A prospective class (issue #237) carries
 * its disclaimer in it: "development split, not the ledger's official held-out".
 */
export function Banner({ children }: { children: ReactNode }) {
  return (
    <div className="disclaimer-banner" role="note">
      {children}
    </div>
  )
}
