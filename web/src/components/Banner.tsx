import type { ReactNode } from 'react'

/**
 * A note a card's figures are never shown without, in the warn style. A prospective class (issue #237) carries
 * its disclaimer in it: "development split, not the ledger's official held-out".
 */
export function Banner({ children }: { children: ReactNode }) {
  return (
    <div className="disclaimer-banner" role="note">
      {children}
    </div>
  )
}
