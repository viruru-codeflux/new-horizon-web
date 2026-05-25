'use client';

import React, { useRef, useEffect, KeyboardEvent, ClipboardEvent, ChangeEvent } from 'react';

interface OTPInputProps {
  value: string;
  onChange: (value: string) => void;
  error?: boolean;
  disabled?: boolean;
}

/**
 * 6-digit OTP input with individual digit boxes.
 * Features: auto-advance, auto-backspace, paste support, error state, auto-focus.
 */
export default function OTPInput({ value, onChange, error = false, disabled = false }: OTPInputProps) {
  const inputRefs = useRef<(HTMLInputElement | null)[]>([]);
  const digits = value.padEnd(6, '').split('').slice(0, 6);

  // Auto-focus the first input on mount
  useEffect(() => {
    inputRefs.current[0]?.focus();
  }, []);

  function handleChange(index: number, e: ChangeEvent<HTMLInputElement>) {
    const inputVal = e.target.value;

    // Only accept single digit
    if (!/^\d?$/.test(inputVal)) return;

    const newDigits = [...digits];
    newDigits[index] = inputVal;
    const newValue = newDigits.join('').replace(/\s/g, '');
    onChange(newValue);

    // Auto-advance to next input
    if (inputVal && index < 5) {
      inputRefs.current[index + 1]?.focus();
    }
  }

  function handleKeyDown(index: number, e: KeyboardEvent<HTMLInputElement>) {
    // Auto-backspace: if current box is empty and backspace is pressed, move to previous
    if (e.key === 'Backspace' && !digits[index] && index > 0) {
      e.preventDefault();
      const newDigits = [...digits];
      newDigits[index - 1] = '';
      onChange(newDigits.join('').replace(/\s/g, ''));
      inputRefs.current[index - 1]?.focus();
    }

    // Arrow key navigation
    if (e.key === 'ArrowLeft' && index > 0) {
      inputRefs.current[index - 1]?.focus();
    }
    if (e.key === 'ArrowRight' && index < 5) {
      inputRefs.current[index + 1]?.focus();
    }
  }

  function handlePaste(e: ClipboardEvent<HTMLInputElement>) {
    e.preventDefault();
    const pasted = e.clipboardData.getData('text').replace(/\D/g, '').slice(0, 6);
    if (pasted.length > 0) {
      onChange(pasted);
      // Focus the next empty box or the last box
      const focusIndex = Math.min(pasted.length, 5);
      inputRefs.current[focusIndex]?.focus();
    }
  }

  const baseBoxStyle: React.CSSProperties = {
    width: 52,
    height: 60,
    textAlign: 'center' as const,
    fontSize: 24,
    fontWeight: 700,
    borderRadius: 12,
    border: '2px solid',
    outline: 'none',
    transition: 'all 0.2s ease',
    fontFamily: 'var(--font-sans)',
    caretColor: '#006D77',
  };

  function getBoxStyle(index: number): React.CSSProperties {
    const hasFocus = typeof document !== 'undefined' && document.activeElement === inputRefs.current[index];
    const hasDigit = !!digits[index];

    if (disabled) {
      return {
        ...baseBoxStyle,
        borderColor: '#E0E0E0',
        background: '#F5F5F5',
        color: '#9E9E9E',
        cursor: 'not-allowed',
      };
    }

    if (error) {
      return {
        ...baseBoxStyle,
        borderColor: '#D32F2F',
        background: '#FFF5F5',
        color: '#D32F2F',
        animation: 'shake 0.4s ease-in-out',
      };
    }

    return {
      ...baseBoxStyle,
      borderColor: hasDigit ? '#006D77' : '#D1D5DB',
      background: '#FFFFFF',
      color: '#1A1C1B',
      boxShadow: hasDigit ? '0 0 0 3px rgba(0,109,119,0.08)' : 'none',
    };
  }

  return (
    <>
      <style>{`
        .otp-box:focus {
          border-color: #006D77 !important;
          box-shadow: 0 0 0 3px rgba(0,109,119,0.15) !important;
        }
        @keyframes shake {
          0%, 100% { transform: translateX(0); }
          20% { transform: translateX(-6px); }
          40% { transform: translateX(6px); }
          60% { transform: translateX(-4px); }
          80% { transform: translateX(4px); }
        }
      `}</style>
      <div style={{ display: 'flex', gap: 12, justifyContent: 'center' }}>
        {digits.map((digit, index) => (
          <input
            key={index}
            ref={(el) => { inputRefs.current[index] = el; }}
            type="text"
            inputMode="numeric"
            maxLength={1}
            value={digit}
            disabled={disabled}
            onChange={(e) => handleChange(index, e)}
            onKeyDown={(e) => handleKeyDown(index, e)}
            onPaste={handlePaste}
            onFocus={(e) => e.target.select()}
            className="otp-box"
            style={getBoxStyle(index)}
            aria-label={`OTP digit ${index + 1}`}
          />
        ))}
      </div>
    </>
  );
}
