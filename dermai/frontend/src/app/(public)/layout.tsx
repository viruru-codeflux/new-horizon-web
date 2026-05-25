import TopNavbar from "@/components/layout/TopNavbar";

export default function PublicLayout({
  children,
}: {
  children: React.ReactNode;
}) {
  return (
    <>
      <TopNavbar />
      {/* Push content below the fixed navbar */}
      <main className="pt-16 lg:pt-[72px]">{children}</main>
    </>
  );
}
