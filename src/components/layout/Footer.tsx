import type { Dictionary, Locale } from "../../i18n";

interface FooterProps {
  locale: Locale;
  t: Dictionary;
}

export function Footer({ locale, t }: FooterProps) {
  const year = new Date().getFullYear();
  const blogUrl =
    locale === "zh" ? "https://ursabits.dev/zh/" : "https://ursabits.dev/";

  return (
    <footer className="mt-14">
      <div className="mx-auto max-w-6xl px-4 sm:px-6">
        <div className="border-border flex flex-col items-center justify-between gap-2 border-t py-6 text-xs sm:flex-row">
          <p className="text-muted-foreground">
            © {year}{" "}
            <a
              href={blogUrl}
              target="_blank"
              rel="noopener noreferrer"
              className="text-foreground hover:text-accent font-medium transition-colors"
            >
              UrsaBits
            </a>{" "}
            · tools.ursabits.dev
          </p>
          <p className="text-muted-foreground text-center sm:text-right">
            {t.footer.disclaimer}
          </p>
        </div>
      </div>
    </footer>
  );
}
