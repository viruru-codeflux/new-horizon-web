interface Props {
  level: string
  size?: 'small' | 'medium' | 'large'
}

const STYLES = {
  LOW:     { bg: 'bg-green-100',  text: 'text-green-800',  dot: 'bg-green-500' },
  MEDIUM:  { bg: 'bg-yellow-100', text: 'text-yellow-800', dot: 'bg-yellow-500' },
  HIGH:    { bg: 'bg-orange-100', text: 'text-orange-800', dot: 'bg-orange-500' },
  URGENT:  { bg: 'bg-red-100',    text: 'text-red-800',    dot: 'bg-red-500' },
  UNKNOWN: { bg: 'bg-gray-100',   text: 'text-gray-600',   dot: 'bg-gray-400' },
}

const SIZES = {
  small:  'text-xs px-2 py-0.5',
  medium: 'text-sm px-3 py-1',
  large:  'text-base px-4 py-1.5',
}

export default function RiskBadge({ level, size = 'medium' }: Props) {
  const style = STYLES[level as keyof typeof STYLES] || STYLES.UNKNOWN
  return (
    <span className={`inline-flex items-center gap-1.5 rounded-full font-semibold
      ${style.bg} ${style.text} ${SIZES[size]}`}
    >
      <span className={`w-1.5 h-1.5 rounded-full ${style.dot}`} />
      {level}
    </span>
  )
}
